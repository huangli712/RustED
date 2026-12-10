//
// Project : RustED (风荷)
// File    : src/spectrum/ftlm.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the finite-temperature Lanczos method: thermodynamic sums
//           and expectation values from start vectors in every block
//

use std::f64::consts::TAU;
use std::mem::size_of;

#[cfg(test)]
use std::cell::RefCell;

#[cfg(feature = "parallel")]
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use serde::{Deserialize, Serialize};

use crate::basis::{BlockBasis, Shard, Space};
use crate::complex::Complex;
use crate::error::Error;
use crate::linalg::Rng;
use crate::ops::{Action, Expr};
use crate::spectrum::partial::Noise;

use crate::capacity::{DENSE_BUDGET, EIGH_COPIES};

use crate::capacity::dense;
use crate::linalg::{normalize, tridiagonalize, tridiagonalize_free};

#[cfg(test)]
thread_local! {
    /// The path and the number of samples at a time of every block whose
    /// samples were started, in order, for the tests of the admission.
    static DISPATCHED: RefCell<Vec<(Path, usize)>> = const { RefCell::new(Vec::new()) };
}

/// The start vectors of the finite-temperature Lanczos method.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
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
    /// the dimension on the path that keeps the Krylov bases.
    pub krylov: usize,

    /// The start vectors.
    pub start: Start,

    /// Seed of the pseudo-random generator of `Start::Random`.
    pub seed: u64,

    /// Largest memory, in bytes, of the working vectors of the start
    /// vectors handled at the same time: the Krylov bases are kept when
    /// they fit, otherwise the three-term recurrence without them is used.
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
    /// dimension below the dimension of the block, nor the bias of the
    /// free recurrence of a block whose Krylov bases do not fit the budget.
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
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Contribution {
    /// The lowest Ritz value of the start vector.
    shift: f64,

    /// The traces of one inverse temperature per row: the partition
    /// function, the first and the second moment of the energy, then the
    /// observables.
    rows: Vec<Vec<f64>>,
}

/// One start vector of a sharded estimate, as a part keeps it: the
/// position `b` of its block in the complete list of the blocks, its
/// number `i` among the start vectors of the block, and what it adds to
/// the traces.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Sample {
    /// The position of the block in the complete list of the blocks.
    b: usize,

    /// The number of the start vector among those of the block.
    i: usize,

    /// The lowest Ritz value of the start vector and its traces.
    #[serde(flatten)]
    contribution: Contribution,
}

/// One block of the complete list of the input of an estimate as every
/// part of the run names it: with the inverse temperatures and the
/// number of the observables, the identity of the run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Manifest {
    /// The number of the states of the block.
    dim: usize,

    /// The number of the start vectors of the block, none for a block
    /// without a state.
    count: usize,

    /// The kind of the start vectors.
    start: Start,
}

/// One shard's share of a finite-temperature Lanczos estimate, what
/// `ftlm_part` returns and `ftlm_merge` takes: the shard, the inverse
/// temperatures, the manifest of every block of the input, and the
/// contribution of every start vector the shard took, in the order of
/// the blocks and of the start vectors. It is JSON.
///
/// `ftlm_merge` checks that the parts of a run agree on the inverse
/// temperatures and on the blocks, and that every start vector of every
/// block comes exactly once; that they come of one Hamiltonian, one set
/// of observables and one seed is for the caller to make sure of.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FtlmPart {
    /// The shard the part is one of.
    shard: Shard,

    /// The inverse temperatures of the estimate.
    betas: Vec<f64>,

    /// The number of the observables.
    observables: usize,

    /// Every block of the input, in its order.
    blocks: Vec<Manifest>,

    /// What the start vectors of the shard add to the traces, by block
    /// and by number of the start vector.
    samples: Vec<Sample>,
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
    // `S = ln Z + beta (U - E_min)`, `Z` on the scale of `E_min`: `Z`
    // enters through `U = A / Z` as well
    gradient.fill(0.0);
    gradient[0] = (1.0 - beta * u) / z;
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

/// How the start vectors of a block are handled: the Krylov basis kept,
/// or the three-term recurrence without it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Path {
    /// The Krylov basis of every start vector is kept and
    /// reorthogonalized: the exponentials are exact for a Krylov
    /// dimension equal to the dimension of the block.
    Basis,

    /// The three-term recurrence alone, the vectors regenerated for the
    /// exponentials: the approximation of `Tridiagonal`.
    Free,
}

impl Path {
    /// Block vectors one start vector holds at its peak: the stored
    /// basis and its working vectors, `krylov + max(6, betas +
    /// observables + 2)` of them; the start vector, the three vectors of
    /// the free recurrence and a working one, five, with every
    /// exponential and every image of an observable added when there are
    /// observables.
    fn vectors(self, krylov: usize, betas: usize, observables: usize) -> usize {
        match self {
            Path::Basis => krylov + 6.max(betas + observables + 2),
            Path::Free => {
                5 + if observables == 0 {
                    0
                } else {
                    betas + observables
                }
            }
        }
    }

    /// Block vectors the admission of the path counts against the
    /// budget: the Krylov basis of the stored path; the vectors of the
    /// free recurrence that it allocates, the exponentials and the images
    /// included when there are observables.
    pub(crate) fn admitted(self, krylov: usize, betas: usize, observables: usize) -> usize {
        match self {
            Path::Basis => krylov,
            Path::Free => self.vectors(krylov, betas, observables),
        }
    }

    /// The bytes of the admitted vectors of a start vector of a block of
    /// `dim` states, saturated.
    fn bytes(self, dim: usize, krylov: usize, betas: usize, observables: usize) -> usize {
        self.admitted(krylov, betas, observables)
            .saturating_mul(dim)
            .saturating_mul(size_of::<Complex>())
    }
}

/// The path of a block of `dim` states whose start vectors take at most
/// `krylov` Krylov vectors, `betas` inverse temperatures and
/// `observables` observables: the stored basis when it fits the
/// `budget`, otherwise the free recurrence when its vectors do.
///
/// # Errors
/// Returns `Error::CapacityExceeded` when neither fits, the Krylov basis
/// requested against the budget.
pub(crate) fn path(
    dim: usize,
    krylov: usize,
    betas: usize,
    observables: usize,
    budget: usize,
) -> Result<Path, Error> {
    let basis = Path::Basis.bytes(dim, krylov, betas, observables);
    if basis <= budget {
        return Ok(Path::Basis);
    }
    let free = Path::Free.bytes(dim, krylov, betas, observables);
    if free <= budget {
        return Ok(Path::Free);
    }
    Err(Error::CapacityExceeded {
        requested: basis,
        limit: budget,
    })
}

/// The bytes one start vector of the block holds at its peak: the
/// vectors of its path, each of the dimension of the block, the
/// small dense problem of the spectral measure with the copies of
/// `eigh`, and for a block projected by a structured form the two
/// vectors over the states of its sector the product needs, the lifted
/// start vector and its image.
///
/// Returns `None` when it does not fit a `usize`.
pub(crate) fn sample_peak(
    action: &Action,
    krylov: usize,
    path: Path,
    betas: usize,
    observables: usize,
) -> Option<usize> {
    path.vectors(krylov, betas, observables)
        .checked_mul(action.dim())?
        .checked_mul(size_of::<Complex>())?
        .checked_add(dense(krylov, krylov, EIGH_COPIES + 1))?
        .checked_add(action.lifted_bytes()?)
}

/// The bytes one start vector adds to the contributions kept for the
/// reduction: its record and, per inverse temperature, the slot of a row
/// and the row of `3 + observables` numbers.
///
/// Returns `None` when it does not fit a `usize`.
fn per_sample(betas: usize, observables: usize) -> Option<usize> {
    observables
        .checked_add(3)?
        .checked_mul(8)?
        .checked_add(size_of::<Vec<f64>>())?
        .checked_mul(betas)?
        .checked_add(size_of::<Contribution>())
}

/// The bytes one call may hold: at its peak, and the part of it the
/// operators built for its blocks may hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Limits {
    /// Bytes alive at the peak of the call: the budget of the vectors
    /// and the dense budget.
    pub(crate) total: usize,

    /// Bytes the operators built for the blocks may hold: the dense
    /// budget.
    resident: usize,
}

impl Limits {
    /// The limits of a call with the `budget` for the vectors.
    ///
    /// # Errors
    /// Returns `Error::CapacityExceeded` when the two budgets do not fit
    /// a `usize`.
    pub(crate) fn new(budget: usize) -> Result<Limits, Error> {
        Ok(Limits {
            total: budget
                .checked_add(DENSE_BUDGET)
                .ok_or(uncountable(usize::MAX))?,
            resident: DENSE_BUDGET,
        })
    }
}

/// The way a call is run: within the `limits` of the whole call, with
/// the transition-table representation refused when `table` is false.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Run {
    /// The limits of the whole call.
    limits: Limits,

    /// Whether the transition-table representation may be chosen.
    table: bool,
}

/// `Error::CapacityExceeded` for a count that does not fit a `usize`:
/// the largest number of bytes against the `limit`.
pub(crate) fn uncountable(limit: usize) -> Error {
    Error::CapacityExceeded {
        requested: usize::MAX,
        limit,
    }
}

/// What a call holds at a moment: the operators built for the block under
/// way and the contributions kept from the blocks passed, by the
/// capacity of their allocations. `ltlm` charges what it keeps for its
/// whole call the same way, the eigenvectors of its low states among it.
#[derive(Debug, Default)]
pub(crate) struct Held {
    /// Bytes held by the operators.
    pub(crate) resident: usize,

    /// Bytes held by the kept contributions and the records of the
    /// blocks.
    pub(crate) kept: usize,
}

impl Held {
    /// The allowances of the next operator of a block: what is left of
    /// the limits beside what is held, the peak one and the resident one.
    ///
    /// # Errors
    /// Returns `Error::CapacityExceeded` when what is held already
    /// exceeds a limit, or does not fit a `usize`.
    pub(crate) fn allowances(&self, limits: Limits) -> Result<(usize, usize), Error> {
        if self.resident > limits.resident {
            return Err(Error::CapacityExceeded {
                requested: self.resident,
                limit: limits.resident,
            });
        }
        let held = self
            .resident
            .checked_add(self.kept)
            .ok_or(uncountable(limits.total))?;
        if held > limits.total {
            return Err(Error::CapacityExceeded {
                requested: held,
                limit: limits.total,
            });
        }
        Ok((limits.total - held, limits.resident - self.resident))
    }

    /// Admit the samples of a block: `kept` more bytes of contributions
    /// and one sample of `peak` bytes beside what is held, twice the kept
    /// contributions for the rows of the reduction. The number of samples
    /// at a time is the smallest of the one the `budget` holds samples of
    /// `peak` bytes of and the one the room left in the limits allows,
    /// one at least.
    ///
    /// # Errors
    /// Returns `Error::CapacityExceeded`, before a sample starts, when
    /// they do not fit the limits or a `usize`.
    pub(crate) fn admit(
        &self,
        kept: usize,
        peak: usize,
        budget: usize,
        limits: Limits,
    ) -> Result<usize, Error> {
        let kept = self
            .kept
            .checked_add(kept)
            .ok_or(uncountable(limits.total))?;
        let twice = kept.checked_mul(2).ok_or(uncountable(limits.total))?;
        let needed = self
            .resident
            .checked_add(twice)
            .and_then(|n| n.checked_add(peak))
            .ok_or(uncountable(limits.total))?;
        if needed > limits.total {
            return Err(Error::CapacityExceeded {
                requested: needed,
                limit: limits.total,
            });
        }
        let room = limits.total - self.resident - 2 * kept;
        Ok(at_once(peak, budget).min(room / peak.max(1)).max(1))
    }
}

/// The block vectors of a start vector that the small dense problem of
/// the spectral measure needs, with the copies of `eigh`: refused before
/// the recurrence starts when it exceeds the dense budget.
///
/// # Errors
/// Returns `Error::CapacityExceeded` with the bytes of the small problem
/// against the dense budget.
pub(crate) fn small_problem(krylov: usize) -> Result<usize, Error> {
    let small = dense(krylov, krylov, EIGH_COPIES + 1);
    if small > DENSE_BUDGET {
        return Err(Error::CapacityExceeded {
            requested: small,
            limit: DENSE_BUDGET,
        });
    }
    Ok(small)
}

/// Note the path and the number of samples at a time of a block whose
/// samples start; nothing outside the tests.
#[cfg(test)]
fn note(path: Path, at_once: usize) {
    DISPATCHED.with(|dispatched| dispatched.borrow_mut().push((path, at_once)));
}

/// Note the path and the number of samples at a time of a block whose
/// samples start; nothing outside the tests.
#[cfg(not(test))]
fn note(_: Path, _: usize) {}

/// The contribution of the `start` vector of a block: the spectral
/// measure of its Krylov space for the traces of the Hamiltonian, the
/// exponentials of the shifted Hamiltonian for the observables. By the
/// `path` of the block: the stored basis, or the free recurrence, whose
/// second pass is made only when an observable needs the exponentials.
///
/// # Errors
/// Returns the errors of `tridiagonalize` or of `tridiagonalize_free`,
/// of `eigh` and of the products.
fn contribute(
    action: &Action,
    observables: &[Action],
    start: &[Complex],
    krylov: usize,
    betas: &[f64],
    path: Path,
) -> Result<Contribution, Error> {
    let dim = action.dim();
    let matvec = |x: &[Complex]| action.apply(x);
    match path {
        Path::Basis => {
            let space = tridiagonalize(dim, &matvec, start, krylov)?;
            let (values, weights) = space.spectral_measure()?;
            let shift = values[0];
            let exponentials = space.exp_minus(betas, shift)?;
            // `<r| O e^{-beta H} |r> = <O r| e^{-beta H} r>` for a Hermitian `O`
            let images: Vec<Vec<Complex>> = observables
                .iter()
                .map(|obs| obs.apply(start))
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
        Path::Free => {
            // no exponential without an observable: `z`, `a` and `b`
            // need the spectral measure alone
            let space = tridiagonalize_free(dim, &matvec, start, krylov)?;
            let (values, weights) = space.spectral_measure()?;
            let shift = values[0];
            let images: Vec<Vec<Complex>> = observables
                .iter()
                .map(|obs| obs.apply(start))
                .collect::<Result<_, _>>()?;
            let exponentials: Vec<Vec<Complex>> = if observables.is_empty() {
                Vec::new()
            } else {
                space.exp_minus(dim, &matvec, start, betas, shift)?
            };
            let rows = betas
                .iter()
                .enumerate()
                .map(|(k, &beta)| {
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
                    // `<r| O e^{-beta H} |r> = <O r| e^{-beta H} r>` for a Hermitian `O`
                    row.extend(images.iter().map(|image| {
                        image
                            .iter()
                            .zip(&exponentials[k])
                            .map(|(x, y)| x.conj() * *y)
                            .sum::<Complex>()
                            .re
                    }));
                    row
                })
                .collect();
            Ok(Contribution { shift, rows })
        }
    }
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

/// A vector of the unit norm whose direction is isotropic: every
/// component a Gaussian number `N(0, 1) + i N(0, 1)`, by the Box-Muller
/// transform of two numbers of the `rng`, the vector normalized then.
/// Projected onto a subspace and normalized again the vector is isotropic
/// in that subspace too, which the vectors of `random_unit`, uniform in
/// the cube, are not: `ltlm` starts from them.
pub(crate) fn gaussian_unit(dim: usize, rng: &mut Rng) -> Vec<Complex> {
    let mut v: Vec<Complex> = (0..dim)
        .map(|_| {
            // the radius `sqrt(-2 ln u)` of a number `u` in `(0, 1]` and
            // the angle `2 pi w` of a number `w` in `[0, 1)`
            let radius = (-2.0 * (1.0 - rng.next()).ln()).sqrt();
            Complex::from_polar(radius, TAU * rng.next())
        })
        .collect();
    normalize(&mut v);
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
pub(crate) fn over<T: Send>(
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
/// the feature `parallel` is on, as many as the `budget` holds the
/// admitted vectors of `basis_bytes` of.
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
/// of every vector: exact for a Krylov dimension equal to the dimension
/// of the block when the Krylov bases fit `opts.budget`; a block whose
/// bases do not fit is handled by the three-term recurrence without
/// them, an approximation (see `Tridiagonal`). The sampling error remains
/// and is reported as the standard error, propagated from the full
/// covariance of the sums.
///
/// The sums are shifted by the lowest Ritz value met, `E_min`: the
/// partition function is reported on that scale. At `beta = 0` the free
/// energy is `None`, the entropy `ln D` and the heat capacity zero.
/// Observables must not leave a block. A block is applied through its
/// transition table when it fits the budget, on the fly otherwise. The
/// start vectors are handled in parallel when the feature `parallel` is
/// on, as many at the same time as `opts.budget` holds the vectors of;
/// a large block, whose product is itself shared among the threads,
/// handles one start vector at a time. The memory of the whole call
/// is accounted: the operators, the contributions and the samples together
/// never exceed `opts.budget` and the dense budget added.
///
/// A call cut into shards is `ftlm_part` and `ftlm_merge`: the parts of
/// the shards of one call give this estimate, bit for bit.
///
/// # Errors
/// Returns `Error::InvalidInput` for no Krylov vector, fewer than two
/// samples for `Start::Random`, an inverse
/// temperature that is not finite and non-negative and blocks without a
/// state; `Error::HermiticityViolation` when `h` or an observable is not
/// Hermitian on a block or leaves it; `Error::CapacityExceeded` when
/// neither the Krylov bases nor the vectors of the free recurrence of a
/// block fit `opts.budget`, when the small dense problem of a Krylov
/// space exceeds the dense budget, or when the operators, the
/// contributions and one sample do not fit the budget of the call; and
/// the errors of `tridiagonalize`, of `tridiagonalize_free` and of
/// `eigh`.
pub fn ftlm(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    betas: &[f64],
    observables: &[Expr],
    opts: &FtlmOpts,
) -> Result<Vec<Ftlm>, Error> {
    ftlm_as(h, space, blocks, betas, observables, opts, true)
}

/// `ftlm` with the transition-table representation refused when
/// `table` is false.
///
/// # Errors
/// Returns the errors of `ftlm`.
fn ftlm_as(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    betas: &[f64],
    observables: &[Expr],
    opts: &FtlmOpts,
    table: bool,
) -> Result<Vec<Ftlm>, Error> {
    ftlm_within(
        h,
        space,
        blocks,
        betas,
        observables,
        opts,
        Run {
            limits: Limits::new(opts.budget)?,
            table,
        },
    )
}

/// The inputs of a call as its blocks are taken one by one.
#[derive(Clone, Copy)]
struct Call<'a> {
    /// The Hamiltonian.
    h: &'a Expr,

    /// The space.
    space: &'a Space,

    /// The inverse temperatures.
    betas: &'a [f64],

    /// The observables.
    observables: &'a [Expr],

    /// The options.
    opts: &'a FtlmOpts,

    /// The limits of the whole call.
    limits: Limits,

    /// Whether the transition-table representation may be chosen.
    table: bool,
}

/// The number of the start vectors of a block of `dim` states under the
/// `opts`: the samples of a random start, the states of the block for a
/// basis start, none for a block without a state.
fn samples_of(dim: usize, opts: &FtlmOpts) -> usize {
    if dim == 0 {
        return 0;
    }
    match opts.start {
        Start::Random => opts.samples,
        Start::Basis => dim,
    }
}

/// The start vectors of a block a run takes: the numbers
/// `first + k * step`, `k = 0..count`, among those of the block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Progression {
    /// The smallest number taken.
    first: usize,

    /// The step from one number taken to the next.
    step: usize,

    /// The number of the start vectors taken.
    count: usize,
}

impl Progression {
    /// The `k`-th number taken.
    fn at(&self, k: usize) -> usize {
        self.first + k * self.step
    }

    /// The numbers of the start vectors the `shard` takes among the
    /// `count` of the block at the position `b` of the complete list:
    /// those with `(b + i) % shard.count == shard.index`, judged by a
    /// modular addition that cannot overflow.
    fn of(b: usize, count: usize, shard: Shard) -> Progression {
        let step = shard.count;
        let first = (shard.index + step - b % step) % step;
        Progression {
            first,
            step,
            count: if first < count {
                (count - first).div_ceil(step)
            } else {
                0
            },
        }
    }
}

/// What the call without shards holds before the block under way of a
/// shard: the records of the blocks and the contributions of the blocks
/// before it, with every one of their samples, and what the operators of
/// the block hold meanwhile. It serves the choice of the representation
/// of the operators of the shard alone, so that a block is represented
/// as it is when the call is not cut.
#[derive(Debug, Default)]
struct Whole {
    /// Bytes held by the operators.
    resident: usize,

    /// Bytes held by the kept contributions and the records of the
    /// blocks.
    kept: usize,
}

impl Whole {
    /// The allowances of the next operator of the block as the call
    /// without shards sees them: by subtractions that stop at zero,
    /// since a call that could not hold what it holds already keeps no
    /// transition table.
    fn allowances(&self, limits: Limits) -> (usize, usize) {
        (
            limits
                .total
                .saturating_sub(self.resident.saturating_add(self.kept)),
            limits.resident.saturating_sub(self.resident),
        )
    }
}

/// `ftlm_as` within the `limits` of the whole call: the operators of a
/// block built one at a time, each within what the call holds already,
/// their bytes charged while the block lasts; the samples of a block
/// started once its contributions, the rows of the reduction and one
/// sample fit beside the operators and the contributions kept.
///
/// # Errors
/// Returns the errors of `ftlm`.
fn ftlm_within(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    betas: &[f64],
    observables: &[Expr],
    opts: &FtlmOpts,
    run: Run,
) -> Result<Vec<Ftlm>, Error> {
    let Run { limits, table } = run;
    check(opts, betas)?;
    let call = Call {
        h,
        space,
        betas,
        observables,
        opts,
        limits,
        table,
    };
    // the contributions of every start vector of every block, and the
    // records of the blocks
    let mut data: Vec<(usize, bool, Vec<Contribution>)> = Vec::with_capacity(blocks.len());
    let mut held = Held {
        resident: 0,
        kept: size_of::<(usize, bool, Vec<Contribution>)>()
            .checked_mul(blocks.len())
            .ok_or(uncountable(limits.total))?,
    };
    for (b, basis) in blocks.iter().enumerate() {
        if basis.is_empty() {
            continue;
        }
        let (dim, contributions) = take_block(
            &call,
            basis,
            b,
            Progression {
                first: 0,
                step: 1,
                count: samples_of(basis.len(), opts),
            },
            &mut held,
            None,
        )?;
        data.push((dim, opts.start == Start::Random, contributions));
    }
    assemble(
        betas,
        observables.len(),
        held.kept,
        0,
        limits.total,
        &mut Data(&data),
    )
}

/// The samples of the block `basis` at the position `b` of the complete
/// list of the blocks, the `samples` of its start vectors: the operators
/// of the block built one at a time, each within what the run holds
/// already (`held`), their bytes charged while the block lasts; the
/// samples started once the contributions, the rows of the reduction and
/// one sample fit beside the operators and the contributions kept. For a
/// shard (`whole` counting what the call without shards holds) an
/// operator keeps its transition table only when that call would keep
/// it. The dimension of the block and the contributions of its samples,
/// in their order.
///
/// # Errors
/// Returns the errors of `ftlm`.
fn take_block(
    call: &Call<'_>,
    basis: &BlockBasis,
    b: usize,
    samples: Progression,
    held: &mut Held,
    mut whole: Option<&mut Whole>,
) -> Result<(usize, Vec<Contribution>), Error> {
    let Call {
        h,
        space: _,
        betas,
        observables,
        opts,
        limits,
        table: _,
    } = *call;
    // the Hamiltonian, then the observables, one at a time
    let (peak, resident) = held.allowances(limits)?;
    let action = operator(call, h, basis, peak, resident, whole.as_deref())?;
    let action_bytes = action.bytes();
    held.resident += action_bytes;
    if let Some(whole) = whole.as_deref_mut() {
        whole.resident += action_bytes;
    }
    let mut ops: Vec<Action> = Vec::with_capacity(observables.len());
    let ops_bytes = ops.capacity() * size_of::<Action>();
    held.kept += ops_bytes;
    if let Some(whole) = whole.as_deref_mut() {
        whole.kept += ops_bytes;
    }
    // what the observables hold, released with the block
    let mut ops_resident = 0usize;
    for op in observables {
        let (peak, resident) = held.allowances(limits)?;
        let built = operator(call, op, basis, peak, resident, whole.as_deref())?;
        let bytes = built.bytes();
        held.resident += bytes;
        ops_resident += bytes;
        if let Some(whole) = whole.as_deref_mut() {
            whole.resident += bytes;
        }
        ops.push(built);
    }

    let dim = action.dim();
    let count = samples.count;
    let krylov = opts.krylov.min(dim);
    // the small dense problem of every start vector, then the path
    // of the block and the peak of one sample: refused before any
    // large allocation
    small_problem(krylov)?;
    let path = path(dim, krylov, betas.len(), observables.len(), opts.budget)?;
    let peak = sample_peak(&action, krylov, path, betas.len(), observables.len())
        .ok_or(uncountable(limits.total))?;
    if peak > limits.total {
        return Err(Error::CapacityExceeded {
            requested: peak,
            limit: limits.total,
        });
    }
    // the contributions of the block are reserved before its samples
    // start
    let block = per_sample(betas.len(), observables.len())
        .and_then(|per| per.checked_mul(count))
        .ok_or(uncountable(limits.total))?;
    let at_once = held.admit(block, peak, opts.budget, limits)?;
    let start = |k: usize| start_of(opts.start, dim, opts.seed, b, samples.at(k));
    let contributions = if action.rows_parallel() {
        // the product of the rows of the block takes the threads: the
        // start vectors one at a time, outside the pools of `over`
        note(path, 1);
        (0..count)
            .map(|k| contribute(&action, &ops, &start(k), krylov, betas, path))
            .collect::<Result<Vec<_>, Error>>()?
    } else {
        note(path, at_once);
        over(count, at_once, |k| {
            contribute(&action, &ops, &start(k), krylov, betas, path)
        })?
    };
    held.kept += block;
    // the operators of the block go with the block
    drop(ops);
    drop(action);
    held.resident -= action_bytes + ops_resident;
    held.kept -= ops_bytes;
    if let Some(whole) = whole {
        whole.resident -= action_bytes + ops_resident;
        whole.kept -= ops_bytes;
    }
    Ok((dim, contributions))
}

/// The operator `expr` on the block `basis` within the `peak` and
/// `resident` allowances: by `Action::on_block_within`, except that for
/// a shard (`whole`) a transition table is kept only when the call
/// without shards, holding what `whole` counts, would keep it too;
/// otherwise the block is built once more without the candidate.
///
/// # Errors
/// Returns the errors of `Action::on_block_within` and of
/// `Action::table_under`.
fn operator<'a>(
    call: &Call<'_>,
    expr: &Expr,
    basis: &'a BlockBasis,
    peak: usize,
    resident: usize,
    whole: Option<&Whole>,
) -> Result<Action<'a>, Error> {
    let action =
        Action::on_block_within(call.space, expr, basis, true, peak, resident, call.table)?;
    if let (Some(whole), BlockBasis::Fock(sector)) = (whole, basis)
        && matches!(action, Action::Table { .. })
    {
        let (whole_peak, whole_resident) = whole.allowances(call.limits);
        if !Action::table_under(call.space, expr, sector, whole_peak, whole_resident)? {
            drop(action);
            return Action::on_block_within(call.space, expr, basis, true, peak, resident, false);
        }
    }
    Ok(action)
}

/// The blocks of a run as `assemble` visits them: every block once, its
/// samples in their order.
trait Source<'a> {
    /// Hand every block to the `visitor`: its number of states, whether
    /// its samples are sampled ones, and its contributions.
    fn visit(
        &mut self,
        visitor: &mut dyn FnMut(usize, bool, &mut dyn Iterator<Item = &'a Contribution>),
    );
}

/// The samples of a run that was not cut, in the order of the blocks.
struct Data<'a>(&'a [(usize, bool, Vec<Contribution>)]);

impl<'a> Source<'a> for Data<'a> {
    fn visit(
        &mut self,
        visitor: &mut dyn FnMut(usize, bool, &mut dyn Iterator<Item = &'a Contribution>),
    ) {
        let data = self.0;
        for (dim, sampled, contributions) in data {
            visitor(*dim, *sampled, &mut contributions.iter());
        }
    }
}

/// The thermodynamics of the samples of a run at every inverse
/// temperature of `betas`, for `observables` observables: the sums
/// shifted by the lowest Ritz value met, `E_min`, summed as `ftlm` sums
/// them, every quantity with the standard error the covariance of the
/// sums gives. The `held` bytes the run keeps are counted beside the
/// rows of the reduction, the covariance and the outputs, within the
/// `limit`; a sample takes `extra` bytes beside its row.
///
/// # Errors
/// Returns `Error::InvalidInput` when no start vector is met, as `ftlm`
/// does for blocks without a state, and `Error::CapacityExceeded` when
/// the rows of the reduction, the covariance and the outputs do not fit
/// beside what is held.
fn assemble(
    betas: &[f64],
    observables: usize,
    held: usize,
    extra: usize,
    limit: usize,
    source: &mut dyn Source,
) -> Result<Vec<Ftlm>, Error> {
    let width = observables + 3;
    // the lowest Ritz value met, and the number of the samples
    let mut e_ref = f64::INFINITY;
    let mut count = Some(0usize);
    source.visit(&mut |_, _, samples| {
        for c in samples {
            e_ref = e_ref.min(c.shift);
            count = count.and_then(|n| n.checked_add(1));
        }
    });
    if !e_ref.is_finite() {
        return Err(Error::InvalidInput(
            "ftlm: the blocks hold no state".to_owned(),
        ));
    }
    // the rows of one inverse temperature, the covariance and the outputs
    // beside the kept contributions
    let row = observables
        .checked_add(3)
        .and_then(|n| n.checked_mul(8))
        .and_then(|n| n.checked_add(size_of::<Vec<f64>>()))
        .and_then(|n| n.checked_add(extra))
        .ok_or(uncountable(limit))?;
    let rows = count
        .and_then(|n| n.checked_mul(row))
        .ok_or(uncountable(limit))?;
    let needed = held
        .checked_add(rows)
        .and_then(|n| n.checked_add(width.checked_mul(width)?.checked_mul(8)?))
        .and_then(|n| n.checked_add(betas.len().checked_mul(size_of::<Ftlm>())?))
        .ok_or(uncountable(limit))?;
    if needed > limit {
        return Err(Error::CapacityExceeded {
            requested: needed,
            limit,
        });
    }
    // the sums at every inverse temperature, the contributions rescaled to the reference
    let mut found = Vec::with_capacity(betas.len());
    for (k, &beta) in betas.iter().enumerate() {
        let mut sums = Sums::new(width);
        source.visit(&mut |dim, sampled, samples| {
            let rows: Vec<Vec<f64>> = samples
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
            sums.add(dim, &rows, sampled);
        });
        found.push(thermodynamics(beta, e_ref, &sums));
    }
    Ok(found)
}

/// One shard of `ftlm`: the start vectors of the `(block, sample)` pairs
/// the `shard` holds among those of the complete input, a non-empty
/// block at the position `b` and the start vector number `i` when
/// `(b + i) % shard.count == shard.index`. Every start vector is the one
/// of `ftlm` for the same `(seed, b, i)`, bit for bit, and the operators
/// of a block are represented as `ftlm` represents them, so that
/// `ftlm_merge` of the parts of every shard gives the estimate of `ftlm`
/// itself. Only the blocks the shard takes a start vector of are built.
/// The memory is accounted as `ftlm` accounts it, for the contributions
/// and the samples of the shard and by the layout of the records of the
/// part.
///
/// The part keeps the traces of every start vector it took, and is
/// written as JSON: the caller holds that memory, about three times the
/// data while it is written.
///
/// # Errors
/// Returns `Error::InvalidInput` for a shard without shards or whose
/// index is not below their number, and the errors of `ftlm`.
pub fn ftlm_part(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    betas: &[f64],
    observables: &[Expr],
    opts: &FtlmOpts,
    shard: Shard,
) -> Result<FtlmPart, Error> {
    part_within(
        &Call {
            h,
            space,
            betas,
            observables,
            opts,
            limits: Limits::new(opts.budget)?,
            table: true,
        },
        blocks,
        shard,
    )
}

/// `ftlm_part` within the `call`: its shard judged first, it does not
/// come through the options; the blocks the shard takes a start vector
/// of taken one by one, the bytes of the part held from its manifest on;
/// the transition tables kept as the call without shards would keep
/// them; the records of the samples admitted before they are reserved.
///
/// # Errors
/// Returns the errors of `ftlm_part`.
fn part_within(call: &Call<'_>, blocks: &[BlockBasis], shard: Shard) -> Result<FtlmPart, Error> {
    let Call {
        h: _,
        space: _,
        betas,
        observables,
        opts,
        limits,
        table: _,
    } = *call;
    if shard.count == 0 || shard.index >= shard.count {
        return Err(Error::InvalidInput(format!(
            "ftlm_part: the shard {} of {} shards",
            shard.index, shard.count
        )));
    }
    check(opts, betas)?;
    // the identity of the run: every block of the input, its number of
    // start vectors and the kind of the start
    let manifest: Vec<Manifest> = blocks
        .iter()
        .map(|basis| Manifest {
            dim: basis.len(),
            count: samples_of(basis.len(), opts),
            start: opts.start,
        })
        .collect();
    // what the part holds from the start: its manifest, the records of
    // its blocks and its inverse temperatures
    let kept = size_of::<Manifest>()
        .checked_add(size_of::<(usize, Progression, Vec<Contribution>)>())
        .and_then(|n| n.checked_mul(blocks.len()))
        .and_then(|n| n.checked_add(betas.len().checked_mul(size_of::<f64>())?))
        .ok_or(uncountable(limits.total))?;
    let mut data: Vec<(usize, Progression, Vec<Contribution>)> = Vec::with_capacity(blocks.len());
    let mut held = Held { resident: 0, kept };
    let mut whole = Whole {
        resident: 0,
        kept: size_of::<(usize, bool, Vec<Contribution>)>()
            .checked_mul(blocks.len())
            .ok_or(uncountable(limits.total))?,
    };
    let mut count = 0usize;
    for (b, basis) in blocks.iter().enumerate() {
        if basis.is_empty() {
            continue;
        }
        let samples = Progression::of(b, manifest[b].count, shard);
        if samples.count > 0 {
            let (_, contributions) =
                take_block(call, basis, b, samples, &mut held, Some(&mut whole))?;
            count = count
                .checked_add(samples.count)
                .ok_or(uncountable(limits.total))?;
            data.push((b, samples, contributions));
        }
        // the call without shards keeps the contributions of every
        // sample of the block once it is passed
        whole.kept += per_sample(betas.len(), observables.len())
            .and_then(|per| per.checked_mul(manifest[b].count))
            .ok_or(uncountable(limits.total))?;
    }
    // the records of the shard beside the contributions of its blocks:
    // admitted before they are reserved
    let records = size_of::<Sample>()
        .checked_mul(count)
        .ok_or(uncountable(limits.total))?;
    let needed = held
        .kept
        .checked_add(records)
        .ok_or(uncountable(limits.total))?;
    if needed > limits.total {
        return Err(Error::CapacityExceeded {
            requested: needed,
            limit: limits.total,
        });
    }
    let mut samples = Vec::with_capacity(count);
    for (b, progression, contributions) in data {
        samples.extend(
            contributions
                .into_iter()
                .enumerate()
                .map(|(k, contribution)| Sample {
                    b,
                    i: progression.at(k),
                    contribution,
                }),
        );
    }
    Ok(FtlmPart {
        shard,
        betas: betas.to_vec(),
        observables: observables.len(),
        blocks: manifest,
        samples,
    })
}

/// The parts of a run spliced back: every block with start vectors with
/// its entry in the manifest and its samples, by their numbers.
struct Gathered<'a> {
    /// The inverse temperatures.
    betas: &'a [f64],

    /// The number of the observables.
    observables: usize,

    /// Every block with start vectors: its entry in the manifest and its
    /// samples, by their numbers.
    blocks: Vec<(&'a Manifest, Vec<&'a Sample>)>,
}

impl<'a> Source<'a> for Gathered<'a> {
    fn visit(
        &mut self,
        visitor: &mut dyn FnMut(usize, bool, &mut dyn Iterator<Item = &'a Contribution>),
    ) {
        for (block, samples) in &self.blocks {
            let sampled = block.start == Start::Random;
            visitor(
                block.dim,
                sampled,
                &mut samples.iter().map(|sample| &sample.contribution),
            );
        }
    }
}

/// The estimate of `ftlm` from the `parts` of its shards: the parts
/// checked, spliced back in the order of the blocks and of the start
/// vectors, and summed as `ftlm` sums them. With the parts of every
/// shard of one call the result is that of the call itself, bit for
/// bit.
///
/// A part is refused, with a message telling what is wrong, when the
/// parts do not agree on the inverse temperatures or on the blocks of
/// the input (their dimensions, their numbers of start vectors, the kind
/// of the start and the number of the observables), when two parts are
/// the same shard, when the number of a shard is not below their number,
/// when a part holds a start vector outside the list of the blocks or
/// not one of its own shard's, when a start vector of a block is missing
/// (the shards are not all there) or comes twice, when the traces do
/// not have a row per inverse temperature of `3 + observables` finite
/// numbers, or when no start vector is met at all. The parts must come
/// of one Hamiltonian, one set of observables and one seed: that is for
/// the caller to make sure of.
///
/// The rows of the reduction are held beside the parts, within the dense
/// budget alone.
///
/// # Errors
/// Returns `Error::InvalidInput` as told above, and
/// `Error::CapacityExceeded` when the rows of the reduction of all the
/// parts, the covariance and the outputs do not fit the dense budget.
pub fn ftlm_merge(parts: &[FtlmPart]) -> Result<Vec<Ftlm>, Error> {
    let mut gathered = gather(parts)?;
    let Gathered {
        betas, observables, ..
    } = &gathered;
    assemble(
        betas,
        *observables,
        0,
        size_of::<&Sample>(),
        DENSE_BUDGET,
        &mut gathered,
    )
}

/// The `parts` of one run checked and spliced back, the checks of
/// `ftlm_merge`.
///
/// # Errors
/// Returns the errors of `ftlm_merge`.
fn gather(parts: &[FtlmPart]) -> Result<Gathered<'_>, Error> {
    let Some(first) = parts.first() else {
        return Err(Error::InvalidInput(
            "ftlm_merge: no part to merge".to_owned(),
        ));
    };
    for (k, part) in parts.iter().enumerate() {
        if part.shard.count == 0 || part.shard.index >= part.shard.count {
            return Err(Error::InvalidInput(format!(
                "ftlm_merge: the part {k} is the shard {} of {} shards, the index of a shard is below their number",
                part.shard.index, part.shard.count
            )));
        }
        if part.shard.count != first.shard.count {
            return Err(Error::InvalidInput(format!(
                "ftlm_merge: the part {k} is one of {} shards, the first part of {}",
                part.shard.count, first.shard.count
            )));
        }
        if part.betas != first.betas {
            return Err(Error::InvalidInput(format!(
                "ftlm_merge: the part {k} was taken at other inverse temperatures than the first part"
            )));
        }
        let other = if part.observables != first.observables {
            Some(format!(
                "{} observables against {}",
                part.observables, first.observables
            ))
        } else if part.blocks.len() != first.blocks.len() {
            Some(format!(
                "{} blocks against {}",
                part.blocks.len(),
                first.blocks.len()
            ))
        } else {
            part.blocks
                .iter()
                .zip(&first.blocks)
                .enumerate()
                .find(|(_, (one, other))| one != other)
                .map(|(b, (one, other))| {
                    format!(
                        "the block {b} of {} states, {} start vectors of {:?} against {}, {} and {:?}",
                        one.dim, one.count, one.start, other.dim, other.count, other.start
                    )
                })
        };
        if let Some(other) = other {
            return Err(Error::InvalidInput(format!(
                "ftlm_merge: the part {k} was taken on other blocks than the first part: {other}"
            )));
        }
    }
    for (k, part) in parts.iter().enumerate() {
        if parts[..k]
            .iter()
            .any(|other| other.shard.index == part.shard.index)
        {
            return Err(Error::InvalidInput(format!(
                "ftlm_merge: the part {k} is the shard {} of {} a second time",
                part.shard.index, part.shard.count
            )));
        }
    }
    // the rows of the reduction of all the parts, the covariance and the
    // outputs: within the dense budget, checked before the samples are
    let width = first.observables + 3;
    let reduction = parts
        .iter()
        .try_fold(0usize, |sum, part| sum.checked_add(part.samples.len()))
        .and_then(|count| {
            width
                .checked_mul(8)?
                .checked_add(size_of::<Vec<f64>>())?
                .checked_add(size_of::<&Sample>())?
                .checked_mul(count)
        })
        .and_then(|n| n.checked_add(width.checked_mul(width)?.checked_mul(8)?))
        .and_then(|n| n.checked_add(first.betas.len().checked_mul(size_of::<Ftlm>())?))
        .ok_or(uncountable(DENSE_BUDGET))?;
    if reduction > DENSE_BUDGET {
        return Err(Error::CapacityExceeded {
            requested: reduction,
            limit: DENSE_BUDGET,
        });
    }
    for (k, part) in parts.iter().enumerate() {
        for (n, sample) in part.samples.iter().enumerate() {
            // the samples of a part come in the order of the blocks and
            // of the start vectors
            if n > 0 {
                let before = &part.samples[n - 1];
                if before.b > sample.b || (before.b == sample.b && before.i >= sample.i) {
                    return Err(Error::InvalidInput(format!(
                        "ftlm_merge: the samples of the part {k} are not in the order of the blocks and of the start vectors, from the sample {n}"
                    )));
                }
            }
            let Some(block) = part.blocks.get(sample.b) else {
                return Err(Error::InvalidInput(format!(
                    "ftlm_merge: the part {k} holds a sample of the block {}, the input has {} blocks",
                    sample.b,
                    part.blocks.len()
                )));
            };
            if sample.i >= block.count {
                return Err(Error::InvalidInput(format!(
                    "ftlm_merge: the part {k} holds the start vector {} of the block {}, which has {}",
                    sample.i, sample.b, block.count
                )));
            }
            if (sample.b % part.shard.count + sample.i % part.shard.count) % part.shard.count
                != part.shard.index
            {
                return Err(Error::InvalidInput(format!(
                    "ftlm_merge: the part {k}, the shard {} of {}, holds the start vector {} of the block {}, not one of its own",
                    part.shard.index, part.shard.count, sample.i, sample.b
                )));
            }
            if !sample.contribution.shift.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "ftlm_merge: the part {k} holds a start vector of the block {} whose Ritz value is not finite",
                    sample.b
                )));
            }
            if sample.contribution.rows.len() != part.betas.len() {
                return Err(Error::InvalidInput(format!(
                    "ftlm_merge: the part {k} holds a sample of the block {} with {} rows of traces for {} inverse temperatures",
                    sample.b,
                    sample.contribution.rows.len(),
                    part.betas.len()
                )));
            }
            for row in &sample.contribution.rows {
                if row.len() != width {
                    return Err(Error::InvalidInput(format!(
                        "ftlm_merge: the part {k} holds a sample of the block {} with a trace of {} numbers for {} observables",
                        sample.b,
                        row.len(),
                        first.observables
                    )));
                }
                if row.iter().any(|x| !x.is_finite()) {
                    return Err(Error::InvalidInput(format!(
                        "ftlm_merge: the part {k} holds a sample of the block {} with a trace that is not finite",
                        sample.b
                    )));
                }
            }
        }
    }
    // every block with start vectors: the runs of the parts put in the
    // order of the numbers of the start vectors, each one exactly once;
    // the blocks whose start vectors are not all here named together
    let mut blocks = Vec::new();
    let mut missing = Vec::new();
    for (b, block) in first.blocks.iter().enumerate() {
        // a block without a state has no start vector to find
        if block.count == 0 {
            continue;
        }
        // the samples of the block in every part: one run each, by the
        // order of the parts, then by their numbers
        let runs: Vec<(usize, usize)> = parts
            .iter()
            .map(|part| {
                (
                    part.samples.partition_point(|sample| sample.b < b),
                    part.samples.partition_point(|sample| sample.b <= b),
                )
            })
            .collect();
        let mut merged: Vec<&Sample> = parts
            .iter()
            .zip(&runs)
            .flat_map(|(part, &(next, end))| part.samples[next..end].iter())
            .collect();
        merged.sort_by_key(|sample| sample.i);
        let numbers: Vec<usize> = merged.iter().map(|sample| sample.i).collect();
        let absent: Vec<usize> = (0..block.count)
            .filter(|i| numbers.binary_search(i).is_err())
            .collect();
        if !absent.is_empty() {
            let told = if absent.len() == block.count {
                ", none of them is here".to_owned()
            } else if absent.len() <= 16 {
                format!(", the numbers {absent:?}")
            } else {
                format!(", the first is {}", absent[0])
            };
            missing.push(format!(
                "the block {b} misses {} of its {} start vectors{told}",
                absent.len(),
                block.count
            ));
        }
        blocks.push((block, merged));
    }
    if !missing.is_empty() {
        return Err(Error::InvalidInput(format!(
            "ftlm_merge: the start vectors are not all here: {}",
            missing.join(", ")
        )));
    }
    Ok(Gathered {
        betas: &first.betas,
        observables: first.observables,
        blocks,
    })
}

/// The spectral mass above the thresholds, a diagnostic of what a
/// partial thermal enumeration left out:
/// `sum_p sum_{E_j > above[p]} e^{-beta (E_j - e_ref)} / z_kept`,
/// estimated over the start vectors of the blocks as `ftlm` does, the
/// block applied through its transition table when it fits the budget,
/// on the fly otherwise, one start vector at a time on a large block,
/// with its standard error. `reference` is the shift `e_ref` and the
/// denominator `z_kept`, those of the `PartialThermal` the thresholds
/// come from: `above[p]` the largest eigenvalue the enumeration kept in
/// the block `p`, or below its lowest one when it kept none. The
/// comparison with the `bound` of the enumeration holds only when the
/// degenerate cluster at a threshold is kept as a whole; the standard
/// error covers the sampling alone and not the bias a Krylov dimension
/// below the dimension of a block gives to a step function.
///
/// The tail is not cut into shards: it takes the blocks it is given in
/// one call.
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
    tail_as(
        h,
        space,
        blocks,
        Tail {
            above,
            reference,
            beta,
        },
        opts,
        true,
    )
}

/// What `ftlm_tail` measures: the threshold of every block, the shift
/// `e_ref` with the denominator `z_kept` of the enumeration the
/// thresholds come from, and the inverse temperature.
#[derive(Clone, Copy)]
struct Tail<'a> {
    /// The largest eigenvalue kept in every block, or below its lowest
    /// one when it kept none.
    above: &'a [f64],

    /// The shift `e_ref` and the denominator `z_kept`.
    reference: (f64, f64),

    /// The inverse temperature.
    beta: f64,
}

/// `ftlm_tail` with the transition-table representation refused
/// when `table` is false.
///
/// # Errors
/// Returns the errors of `ftlm_tail`.
fn tail_as(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    tail: Tail<'_>,
    opts: &FtlmOpts,
    table: bool,
) -> Result<Estimate, Error> {
    tail_within(
        h,
        space,
        blocks,
        tail,
        opts,
        Run {
            limits: Limits::new(opts.budget)?,
            table,
        },
    )
}

/// `tail_as` within the `limits` of the whole call. Every block is
/// reduced and released before the next one is built, so only the
/// operator of the block under way and its masses are held; the masses
/// of the block are `count` numbers.
///
/// # Errors
/// Returns the errors of `ftlm_tail`.
fn tail_within(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    tail: Tail<'_>,
    opts: &FtlmOpts,
    run: Run,
) -> Result<Estimate, Error> {
    let Run { limits, table } = run;
    let Tail {
        above,
        reference,
        beta,
    } = tail;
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
    let mut held = Held::default();
    let mut total = 0.0f64;
    let mut variance = 0.0f64;
    for (b, (basis, &threshold)) in blocks.iter().zip(above).enumerate() {
        if basis.is_empty() {
            continue;
        }
        // the Hamiltonian of the block: the samples and the operator of
        // the block passed are released
        let (peak, resident) = held.allowances(limits)?;
        let action = Action::on_block_within(space, h, basis, true, peak, resident, table)?;
        let action_bytes = action.bytes();
        held.resident += action_bytes;
        let dim = action.dim();
        let count = match opts.start {
            Start::Random => opts.samples,
            Start::Basis => dim,
        };
        let krylov = opts.krylov.min(dim);
        small_problem(krylov)?;
        let path = path(dim, krylov, 1, 0, opts.budget)?;
        let peak = sample_peak(&action, krylov, path, 1, 0).ok_or(uncountable(limits.total))?;
        if peak > limits.total {
            return Err(Error::CapacityExceeded {
                requested: peak,
                limit: limits.total,
            });
        }
        let at_once = held.admit(
            count.checked_mul(8).ok_or(uncountable(limits.total))?,
            peak,
            opts.budget,
            limits,
        )?;
        let start = |i: usize| start_of(opts.start, dim, opts.seed, b, i);
        let masses = if action.rows_parallel() {
            // the product of the rows of the block takes the threads: the
            // start vectors one at a time, outside the pools of `over`
            note(path, 1);
            (0..count)
                .map(|i| mass(&action, &start(i), krylov, path, threshold, e_ref, beta))
                .collect::<Result<Vec<_>, Error>>()?
        } else {
            note(path, at_once);
            over(count, at_once, |i| {
                mass(&action, &start(i), krylov, path, threshold, e_ref, beta)
            })?
        };
        let gain = dim as f64 / count as f64;
        total += gain * masses.iter().sum::<f64>();
        if opts.start == Start::Random && count > 1 {
            let mean = masses.iter().sum::<f64>() / count as f64;
            variance += gain * gain * count as f64 / (count as f64 - 1.0)
                * masses.iter().map(|m| (m - mean).powi(2)).sum::<f64>();
        }
        drop(action);
        held.resident -= action_bytes;
    }
    Ok(Estimate {
        mean: total / z_kept,
        error: variance.max(0.0).sqrt() / z_kept,
    })
}

/// The spectral mass of the `start` vector of a block above the
/// `threshold`, by the `path` of the block.
///
/// # Errors
/// Returns the errors of `tridiagonalize` or of `tridiagonalize_free`
/// and of `eigh`.
fn mass(
    action: &Action,
    start: &[Complex],
    krylov: usize,
    path: Path,
    threshold: f64,
    e_ref: f64,
    beta: f64,
) -> Result<f64, Error> {
    let dim = action.dim();
    let matvec = |x: &[Complex]| action.apply(x);
    let (values, weights) = match path {
        Path::Basis => tridiagonalize(dim, &matvec, start, krylov)?.spectral_measure()?,
        Path::Free => tridiagonalize_free(dim, &matvec, start, krylov)?.spectral_measure()?,
    };
    Ok(values
        .iter()
        .copied()
        .zip(weights)
        .filter(|&(theta, _)| theta > threshold)
        .map(|(theta, weight)| weight * (-beta * (theta - e_ref)).exp())
        .sum::<f64>())
}
#[cfg(test)]
mod tests {
    use super::*;

    use std::time::Instant;

    use crate::basis::{
        BlockBasis, Charge, Factor, FactorId, Kind, Projection, Sector, Shard, Spin,
    };
    use crate::models::{Heisenberg, Model};
    use crate::ops::{Action, Allocations, Elem, Term};
    use crate::spectrum::{DiagOpts, ThermalState};
    use crate::symmetry::{Method, Translation};

    use crate::capacity::EIGH_COPIES;
    use crate::ops::PARALLEL_ROWS;

    use crate::capacity::dense;
    use crate::linalg::{Matrix, eigh};
    use crate::models::{heisenberg_model, hubbard_chain};
    use crate::ops::{allocations, forget_allocations};
    use crate::spectrum::diagonalize;
    use crate::symmetry::build_blocks;

    use crate::testing::hubbard;
    use crate::testing::hubbard_ring;
    use crate::testing::{fock_blocks, ring_symmetries, ring_translation, structured};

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

    /// The standard error of the entropy follows the gradient of
    /// `S = ln Z + beta (U - E_min)` with `U = A / Z`: `Z` enters through
    /// `U` as well, `dS / dZ = (1 - beta U) / Z`. The gradient `1 / Z`
    /// alone, the defect of the first version, reports another error.
    #[test]
    fn the_error_of_the_entropy_takes_the_dependence_on_the_partition_sum() {
        let (beta, e_ref) = (3.0, -1.0);
        // `U = 4` and `<H^2> = 17`: the two terms of the gradient apart
        let (z, a, b) = (2.0, 8.0, 34.0);
        let mut sums = Sums::new(3);
        sums.total = vec![z, a, b];
        // unit variances, the covariance of `Z` and `A` a quarter
        for k in 0..3 {
            sums.covariance[k][k] = 1.0;
        }
        sums.covariance[0][1] = 0.25;
        sums.covariance[1][0] = 0.25;
        let found = thermodynamics(beta, e_ref, &sums);
        let u = a / z;
        assert_eq!(found.entropy.mean, z.ln() + beta * (u - e_ref));
        let (dz, da) = ((1.0 - beta * u) / z, beta / z);
        let expected = (dz * dz + da * da + 2.0 * dz * da * 0.25).sqrt();
        assert_eq!(found.entropy.error, expected);
        // the gradients of the other quantities are those of before
        assert_eq!(found.partition.error, 1.0);
        let (dz, da) = (-a / (z * z), 1.0 / z);
        let expected = (dz * dz + da * da + 2.0 * dz * da * 0.25).sqrt();
        assert_eq!(found.energy.error, expected);
        let Some(free) = &found.free else {
            panic!("no free energy at beta = {beta}");
        };
        assert!(
            (free.error - 1.0 / (beta * z)).abs() <= 1e-15,
            "{}",
            free.error
        );
    }

    /// Ten independent seeds of forty start vectors of a complete Krylov
    /// space on the `Sz = 0` sector of the chain of nine sites: the
    /// standard error of the entropy that each seed reports against the
    /// scatter of the ten estimates, within a factor of two. The gradient
    /// `1 / Z` alone, the defect of the first version, reported more than
    /// ten times the scatter here; two hundred seeds give the ratio 0.98.
    #[test]
    fn the_error_of_the_entropy_is_that_of_the_scatter_of_the_seeds() {
        let model = chain(9, 0.3);
        let (space, h) = (&model.space, &model.hamiltonian);
        let blocks = [BlockBasis::Fock(
            Sector::new(space, &[Charge::Sz(1)]).expect("sector"),
        )];
        let beta = 2.0;
        let seeds: Vec<u64> = (0..10).map(|k| 7 * k + 11).collect();
        let (mut estimates, mut errors) = (Vec::new(), Vec::new());
        for &seed in &seeds {
            let opts = FtlmOpts {
                samples: 40,
                krylov: 126,
                seed,
                ..FtlmOpts::default()
            };
            let found = ftlm(h, space, &blocks, &[beta], &[], &opts).expect("ftlm")[0].clone();
            estimates.push(found.entropy.mean);
            errors.push(found.entropy.error);
        }
        let count = estimates.len() as f64;
        let mean = estimates.iter().sum::<f64>() / count;
        let scatter =
            (estimates.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / (count - 1.0)).sqrt();
        let reported = errors.iter().sum::<f64>() / count;
        let ratio = reported / scatter;
        println!("the entropy: reported {reported}, scatter {scatter}, ratio {ratio}");
        assert!(
            (0.5..=2.0).contains(&ratio),
            "the error {reported} against the scatter {scatter}"
        );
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

        // every block keeps its Krylov basis, with the default budget and
        // with the 6400 bytes: the largest block, twenty states, one
        // start vector at a time, the other blocks never more at a time
        // than their own basis allows
        forget();
        let _ = run(100, one_at_a_time);
        let handled = dispatched();
        assert_eq!(handled.len(), 7);
        for (dim, &(path, together)) in [1, 6, 15, 20, 15, 6, 1].iter().zip(&handled) {
            assert_eq!(path, Path::Basis, "the block of {dim} states");
            // never more at a time than the basis alone allowed
            assert!(together <= at_once(dim * dim * size_of::<Complex>(), one_at_a_time));
        }
        assert_eq!(handled[3].1, 1, "the block of twenty states");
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
    /// temperature, a Krylov basis above the budget, no state and an
    /// operator that leaves a block are refused; the tail also refuses
    /// another number of thresholds than blocks and a reference without
    /// a positive denominator; a block of a dense transform is taken, the
    /// identity giving the sums of the Fock sector.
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
        // the identity projection is a block of a dense transform: the
        // sums of the Fock sector, by another path
        let sector = Sector::new(&space, &[Charge::NFermion(2)]).expect("sector");
        let projected = [BlockBasis::Projected(
            Projection::new(sector.clone(), Matrix::identity(6)).expect("projection"),
        )];
        let fock = [BlockBasis::Fock(sector)];
        let opts = FtlmOpts::default();
        let through = ftlm(&h, &space, &projected, &one, &[], &opts).expect("ftlm");
        let reference = ftlm(&h, &space, &fock, &one, &[], &opts).expect("ftlm");
        relatively(&through[0], &reference[0], 1e-10);
        // the threshold half way between the triplet and the odd singlet
        let through =
            ftlm_tail(&h, &space, &projected, &[0.5], (0.0, 1.0), 0.5, &opts).expect("tail");
        let reference = ftlm_tail(&h, &space, &fock, &[0.5], (0.0, 1.0), 0.5, &opts).expect("tail");
        assert!(
            (through.mean - reference.mean).abs() <= 1e-9 * reference.mean.abs(),
            "{} against {}",
            through.mean,
            reference.mean
        );
        assert!(
            (through.error - reference.error).abs() <= 1e-9 * reference.error.abs(),
            "{} against {}",
            through.error,
            reference.error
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

    /// Through the entries the rows path and the transition table give
    /// the same sums and the same tail: the unit vectors of the sectors of
    /// one and two fermions with the full Krylov dimension, the
    /// thresholds halfway between the two lowest levels of every sector.
    #[test]
    fn the_rows_path_and_the_table_give_the_same_sums() {
        let (space, h) = hubbard(6, 1.0, 4.0, 2.0);
        let blocks: Vec<BlockBasis> = fock_blocks(&space)[1..=2].to_vec();
        let opts = FtlmOpts {
            start: Start::Basis,
            krylov: usize::MAX,
            ..FtlmOpts::default()
        };
        let (a, b) = (FactorId::new(0), FactorId::new(1));
        let current = Expr::new(Complex::I, vec![Elem::Create(a), Elem::Annihilate(b)])
            + Expr::new(-Complex::I, vec![Elem::Create(b), Elem::Annihilate(a)]);
        let observables = [number(&space), current];
        let betas = [0.0, 1.0, 5.0];
        let table = ftlm_as(&h, &space, &blocks, &betas, &observables, &opts, true).expect("table");
        let rows = ftlm_as(&h, &space, &blocks, &betas, &observables, &opts, false).expect("rows");
        for (x, y) in table.iter().zip(&rows) {
            for (a, b) in [
                (x.partition.mean, y.partition.mean),
                (x.energy.mean, y.energy.mean),
                (x.entropy.mean, y.entropy.mean),
                (x.heat.mean, y.heat.mean),
            ] {
                assert!((a - b).abs() <= 1e-10 * a.abs(), "{a} against {b}");
            }
            for (x, y) in x.observables.iter().zip(&y.observables) {
                assert!((x.mean - y.mean).abs() <= 1e-10 * x.mean.abs());
            }
        }

        let dense = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("dense");
        let above: Vec<f64> = dense
            .blocks
            .iter()
            .map(|block| (block.evals[0] + block.evals[1]) / 2.0)
            .collect();
        let reference = (table[2].emin, table[2].partition.mean);
        let x = tail_as(
            &h,
            &space,
            &blocks,
            Tail {
                above: &above,
                reference,
                beta: 5.0,
            },
            &opts,
            true,
        )
        .expect("table");
        let y = tail_as(
            &h,
            &space,
            &blocks,
            Tail {
                above: &above,
                reference,
                beta: 5.0,
            },
            &opts,
            false,
        )
        .expect("rows");
        assert!((x.mean - y.mean).abs() <= 1e-9 * x.mean.abs());
        assert!((x.error - y.error).abs() <= 1e-9 * x.error.abs());
    }

    /// The path and the number of samples at a time of every block whose
    /// samples were started since the last `forget`.
    fn dispatched() -> Vec<(Path, usize)> {
        DISPATCHED.with(|dispatched| dispatched.borrow().clone())
    }

    /// Forget the blocks dispatched and the allocations started so far.
    fn forget() {
        DISPATCHED.with(|dispatched| dispatched.borrow_mut().clear());
        forget_allocations();
    }

    /// The bytes of the sparse matrix of `expr` on the `sector`, built
    /// with ample allowances.
    fn table_bytes(space: &Space, expr: &Expr, sector: &Sector) -> usize {
        Action::within(space, expr, sector, true, usize::MAX, usize::MAX, true)
            .expect("table")
            .bytes()
    }

    /// The bytes of the compiled adjoint of `expr` on the `sector`: the
    /// rows path with the table refused, the smallest representation.
    fn rows_bytes(space: &Space, expr: &Expr, sector: &Sector) -> usize {
        Action::within(space, expr, sector, false, usize::MAX, usize::MAX, false)
            .expect("rows")
            .bytes()
    }

    /// The bytes of the records of the blocks and of the contributions
    /// of `count` start vectors per block for every block of `blocks`.
    fn kept_bytes(blocks: usize, count: usize, betas: usize, observables: usize) -> usize {
        size_of::<(usize, bool, Vec<Contribution>)>() * blocks
            + count * per_sample(betas, observables).expect("bytes")
    }

    /// The sector of three up and three down fermions of the 6-site
    /// Hubbard ring, 400 states, with its Hamiltonian and two
    /// observables: the number of fermions and a current of complex
    /// matrix elements.
    fn ring() -> (Space, Expr, BlockBasis, [Expr; 2]) {
        let model = hubbard_chain(6, 1.0, 4.0, 2.0).expect("chain");
        let block = BlockBasis::Fock(
            Sector::new(&model.space, &[Charge::NUp(3), Charge::NDown(3)]).expect("sector"),
        );
        assert_eq!(block.sector().len(), 400);
        let (a, b) = (model.mode(0, Spin::Up), model.mode(1, Spin::Up));
        let current = Expr::new(Complex::I, vec![Elem::Create(a), Elem::Annihilate(b)])
            + Expr::new(-Complex::I, vec![Elem::Create(b), Elem::Annihilate(a)]);
        let observables = [number(&model.space), current];
        (model.space, model.hamiltonian, block, observables)
    }

    /// A block whose Krylov bases do not fit the budget takes the free
    /// recurrence: on the ring sector with `krylov = 30`, the unit basis
    /// vectors and two observables, the sums, the expectation values and
    /// the tail are those of the stored bases within `1e-9` relative; a
    /// budget that holds neither the bases nor the vectors of the
    /// recurrence is refused.
    #[test]
    fn the_free_recurrence_agrees_with_the_stored_bases() {
        let (space, h, block, observables) = ring();
        let blocks = [block];
        let (betas, krylov, dim) = ([0.0, 1.0, 5.0], 30, 400);
        let free = (5 + betas.len() + observables.len()) * dim * size_of::<Complex>();
        let opts = |budget: usize| FtlmOpts {
            start: Start::Basis,
            krylov,
            budget,
            ..FtlmOpts::default()
        };
        let basis = krylov * dim * size_of::<Complex>();
        forget();
        let stored = ftlm_as(
            &h,
            &space,
            &blocks,
            &betas,
            &observables,
            &opts(DENSE_BUDGET),
            true,
        )
        .expect("stored");
        assert_eq!(
            dispatched(),
            vec![(Path::Basis, at_once(basis, DENSE_BUDGET))]
        );
        forget();
        let found =
            ftlm_as(&h, &space, &blocks, &betas, &observables, &opts(free), true).expect("free");
        assert_eq!(dispatched(), vec![(Path::Free, 1)]);
        let relative = |a: f64, b: f64| assert!((a - b).abs() <= 1e-9 * a.abs(), "{a} against {b}");
        for (x, y) in stored.iter().zip(&found) {
            relative(x.partition.mean, y.partition.mean);
            relative(x.energy.mean, y.energy.mean);
            relative(x.entropy.mean, y.entropy.mean);
            relative(x.heat.mean, y.heat.mean);
            for (x, y) in x.observables.iter().zip(&y.observables) {
                relative(x.mean, y.mean);
            }
        }

        let dense = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("dense");
        let above = [0.5 * (dense.blocks[0].evals[0] + dense.blocks[0].evals[1])];
        let reference = (stored[2].emin, stored[2].partition.mean);
        let tail = Tail {
            above: &above,
            reference,
            beta: 5.0,
        };
        let x = tail_as(&h, &space, &blocks, tail, &opts(DENSE_BUDGET), true).expect("stored");
        let y = tail_as(
            &h,
            &space,
            &blocks,
            tail,
            &opts(5 * dim * size_of::<Complex>()),
            true,
        )
        .expect("free");
        relative(x.mean, y.mean);
        relative(x.error, y.error);

        let err = ftlm_as(
            &h,
            &space,
            &blocks,
            &betas,
            &observables,
            &opts(free - 1),
            true,
        )
        .expect_err("refused");
        assert_eq!(
            err,
            Error::CapacityExceeded {
                requested: basis,
                limit: free - 1
            }
        );
    }

    /// The small dense problem of a Krylov space is refused before any
    /// recurrence starts, on the stored path and on the free one: 4900
    /// states with the dimension as Krylov dimension need
    /// `6 * 4900^2 * 16` bytes, beyond the dense budget.
    #[test]
    fn the_small_problem_is_refused_before_the_recurrence() {
        let model = hubbard_chain(8, 1.0, 4.0, 2.0).expect("chain");
        let blocks = [BlockBasis::Fock(
            Sector::new(&model.space, &[Charge::NUp(4), Charge::NDown(4)]).expect("sector"),
        )];
        assert_eq!(blocks[0].sector().len(), 4900);
        let small = dense(4900, 4900, EIGH_COPIES + 1);
        assert!(small > DENSE_BUDGET);
        for budget in [DENSE_BUDGET, 5 * 4900 * size_of::<Complex>()] {
            forget();
            let err = ftlm_as(
                &model.hamiltonian,
                &model.space,
                &blocks,
                &[1.0],
                &[],
                &FtlmOpts {
                    samples: 2,
                    krylov: usize::MAX,
                    budget,
                    ..FtlmOpts::default()
                },
                true,
            )
            .expect_err("refused");
            assert_eq!(
                err,
                Error::CapacityExceeded {
                    requested: small,
                    limit: DENSE_BUDGET
                }
            );
            assert!(dispatched().is_empty());
        }
    }

    /// The peak of one sample is refused before the samples start, by
    /// both entries, with the peak against the total limit: `ftlm` with
    /// three inverse temperatures and two observables, `ftlm_tail` with
    /// one inverse temperature and the workspace of the spectral measure.
    #[test]
    fn the_peak_of_one_sample_is_refused_before_the_samples() {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let blocks: Vec<BlockBasis> = fock_blocks(&space)[3..4].to_vec();
        let sector = blocks[0].sector();
        assert_eq!(sector.len(), 20);
        let action = Action::hermitian(&space, &h, sector).expect("action");
        let krylov = 20;
        let opts = FtlmOpts {
            samples: 4,
            krylov,
            ..FtlmOpts::default()
        };
        let peak = sample_peak(&action, krylov, Path::Basis, 3, 2).expect("peak");
        let limits = Limits {
            total: peak - 1,
            resident: DENSE_BUDGET,
        };
        forget();
        let err = ftlm_within(
            &h,
            &space,
            &blocks,
            &[0.5, 1.0, 2.0],
            &[number(&space), number(&space)],
            &opts,
            Run {
                limits,
                table: true,
            },
        )
        .expect_err("refused");
        assert_eq!(
            err,
            Error::CapacityExceeded {
                requested: peak,
                limit: limits.total
            }
        );
        assert!(dispatched().is_empty());

        let peak = sample_peak(&action, krylov, Path::Basis, 1, 0).expect("peak");
        let limits = Limits {
            total: peak - 1,
            resident: DENSE_BUDGET,
        };
        forget();
        let err = tail_within(
            &h,
            &space,
            &blocks,
            Tail {
                above: &[f64::INFINITY],
                reference: (0.0, 1.0),
                beta: 1.0,
            },
            &opts,
            Run {
                limits,
                table: true,
            },
        )
        .expect_err("refused");
        assert_eq!(
            err,
            Error::CapacityExceeded {
                requested: peak,
                limit: limits.total
            }
        );
        assert!(dispatched().is_empty());
    }

    /// The peak of one sample counts the vectors alive on each path, the
    /// exponentials and the images on the stored basis included, and the
    /// small dense problem; the path is the stored basis when it fits
    /// the budget, the free recurrence below it, a refusal below that;
    /// the samples at a time are one when the budget holds one sample,
    /// more with room.
    #[test]
    fn the_peak_the_path_and_the_samples_at_a_time() {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let blocks: Vec<BlockBasis> = fock_blocks(&space)[3..4].to_vec();
        let action = Action::hermitian(&space, &h, blocks[0].sector()).expect("action");
        let (dim, krylov) = (20, 20);
        let small = dense(krylov, krylov, EIGH_COPIES + 1);
        let vector = dim * size_of::<Complex>();
        assert_eq!(
            sample_peak(&action, krylov, Path::Basis, 54, 2),
            Some((krylov + 58) * vector + small)
        );
        assert_eq!(
            sample_peak(&action, krylov, Path::Basis, 1, 0),
            Some((krylov + 6) * vector + small)
        );
        assert_eq!(
            sample_peak(&action, krylov, Path::Free, 54, 0),
            Some(5 * vector + small)
        );
        assert_eq!(
            sample_peak(&action, krylov, Path::Free, 54, 2),
            Some(61 * vector + small)
        );

        let (basis, free) = (krylov * vector, 5 * vector);
        assert_eq!(path(dim, krylov, 54, 0, basis), Ok(Path::Basis));
        assert_eq!(path(dim, krylov, 54, 0, basis - 1), Ok(Path::Free));
        assert_eq!(path(dim, krylov, 54, 0, free), Ok(Path::Free));
        assert_eq!(
            path(dim, krylov, 54, 0, free - 1),
            Err(Error::CapacityExceeded {
                requested: basis,
                limit: free - 1
            })
        );
        let threads = at_once(1, usize::MAX);
        assert_eq!(at_once(basis, basis), 1);
        assert_eq!(at_once(basis, 10 * basis), threads.min(10));

        // through the entry: the free path handles one start vector at a
        // time when the budget holds its vectors only
        let opts = FtlmOpts {
            samples: 2,
            krylov,
            budget: free,
            ..FtlmOpts::default()
        };
        forget();
        ftlm_as(&h, &space, &blocks, &[1.0], &[], &opts, true).expect("free");
        assert_eq!(dispatched(), vec![(Path::Free, 1)]);
        let opts = FtlmOpts {
            budget: free - 1,
            ..opts
        };
        let err = ftlm_as(&h, &space, &blocks, &[1.0], &[], &opts, true).expect_err("refused");
        assert_eq!(
            err,
            Error::CapacityExceeded {
                requested: basis,
                limit: free - 1
            }
        );
    }

    /// The operators of a block are admitted one at a time against what
    /// the call holds: with a short resident limit the Hamiltonian takes
    /// the rows path, and the observable is refused before its adjoint
    /// is built.
    #[test]
    fn the_second_operator_is_refused_by_the_resident_limit() {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let blocks: Vec<BlockBasis> = fock_blocks(&space)[3..4].to_vec();
        let sector = blocks[0].sector();
        let op = number(&space);
        let (h_rows, op_rows) = (
            rows_bytes(&space, &h, sector),
            rows_bytes(&space, &op, sector),
        );
        // the sparse matrices are the larger representations here
        assert!(table_bytes(&space, &h, sector) > h_rows + op_rows - 1);
        assert!(table_bytes(&space, &op, sector) > op_rows - 1);
        let limits = Limits {
            total: DENSE_BUDGET,
            resident: h_rows + op_rows - 1,
        };
        forget();
        let err = ftlm_within(
            &h,
            &space,
            &blocks,
            &[1.0],
            std::slice::from_ref(&op),
            &FtlmOpts {
                samples: 2,
                krylov: 4,
                ..FtlmOpts::default()
            },
            Run {
                limits,
                table: true,
            },
        )
        .expect_err("refused");
        assert_eq!(
            err,
            Error::CapacityExceeded {
                requested: op_rows,
                limit: op_rows - 1
            }
        );
        let allocated = allocations();
        assert_eq!(
            (
                allocated.compilations,
                allocated.conversions,
                allocated.adjoints
            ),
            (2, 0, 1)
        );
    }

    /// The contributions kept from the blocks passed lower what the next
    /// operator may allocate: the second block is refused before its
    /// compilation, with the bytes of its compiled terms and workspace
    /// against what is left.
    #[test]
    fn the_kept_contributions_lower_the_next_construction() {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let all = fock_blocks(&space);
        let (small, large): (Vec<BlockBasis>, Vec<BlockBasis>) =
            (all[1..2].to_vec(), all[3..4].to_vec());
        let opts = FtlmOpts {
            samples: 2,
            krylov: 4,
            ..FtlmOpts::default()
        };
        // what the large block needs at least: its compiled terms and a
        // workspace, asked with a limit that holds its record alone
        let record = size_of::<(usize, bool, Vec<Contribution>)>();
        let need = match ftlm_within(
            &h,
            &space,
            &large,
            &[1.0],
            &[],
            &opts,
            Run {
                limits: Limits {
                    total: record,
                    resident: DENSE_BUDGET,
                },
                table: true,
            },
        ) {
            Err(Error::CapacityExceeded {
                requested,
                limit: 0,
            }) => requested,
            other => panic!("{other:?}"),
        };
        let kept = kept_bytes(2, opts.samples, 1, 0);
        let limits = Limits {
            total: kept + need - 1,
            resident: DENSE_BUDGET,
        };
        let blocks: Vec<BlockBasis> = small.into_iter().chain(large).collect();
        forget();
        let err = ftlm_within(
            &h,
            &space,
            &blocks,
            &[1.0],
            &[],
            &opts,
            Run {
                limits,
                table: true,
            },
        )
        .expect_err("refused");
        assert_eq!(
            err,
            Error::CapacityExceeded {
                requested: need,
                limit: limits.total - kept
            }
        );
        assert_eq!(allocations().compilations, 1);
    }

    /// `ftlm_tail` reduces and releases every block: with the total limit
    /// of exactly one block's operator, masses and sample, two identical
    /// blocks both pass; with nothing to construct with, the first
    /// Hamiltonian is refused before any buffer.
    #[test]
    fn the_tail_releases_every_block() {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let sector = fock_blocks(&space)[3].sector().clone();
        let blocks = [BlockBasis::Fock(sector.clone()), BlockBasis::Fock(sector)];
        let opts = FtlmOpts {
            samples: 2,
            krylov: 20,
            ..FtlmOpts::default()
        };
        let action = Action::hermitian(&space, &h, blocks[0].sector()).expect("action");
        let peak = sample_peak(&action, 20, Path::Basis, 1, 0).expect("peak");
        let resident = table_bytes(&space, &h, blocks[0].sector());
        let limits = Limits {
            total: resident + 2 * 2 * 8 + peak,
            resident: DENSE_BUDGET,
        };
        let tail = Tail {
            above: &[f64::INFINITY, f64::INFINITY],
            reference: (0.0, 1.0),
            beta: 1.0,
        };
        forget();
        tail_within(
            &h,
            &space,
            &blocks,
            tail,
            &opts,
            Run {
                limits,
                table: true,
            },
        )
        .expect("both blocks");
        assert_eq!(dispatched().len(), 2);

        forget();
        let err = tail_within(
            &h,
            &space,
            &blocks,
            tail,
            &opts,
            Run {
                limits: Limits {
                    total: 0,
                    resident: DENSE_BUDGET,
                },
                table: true,
            },
        )
        .expect_err("refused");
        assert!(matches!(err, Error::CapacityExceeded { limit: 0, .. }));
        assert_eq!(allocations(), Allocations::default());
    }

    /// The operator already resident lowers what the next one may
    /// allocate at its peak: beside the Hamiltonian of a block of twenty
    /// states an observable of three hundred terms is refused before its
    /// compilation, with the bytes of its compiled terms and a workspace
    /// against what is left of the total limit.
    #[test]
    fn the_resident_operator_lowers_the_next_construction() {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let blocks: Vec<BlockBasis> = fock_blocks(&space)[3..4].to_vec();
        let mut many = Expr::new(Complex::from(1e-30), vec![Elem::Number(FactorId::new(0))]);
        for k in 1..300 {
            let term = Elem::Number(FactorId::new(k % space.n_factors()));
            many = many + Expr::new(Complex::from(1e-30 * (k + 1) as f64), vec![term]);
        }
        let opts = FtlmOpts {
            samples: 2,
            krylov: 4,
            ..FtlmOpts::default()
        };
        let record = size_of::<(usize, bool, Vec<Contribution>)>();
        let need = match ftlm_within(
            &many,
            &space,
            &blocks,
            &[1.0],
            &[],
            &opts,
            Run {
                limits: Limits {
                    total: record,
                    resident: DENSE_BUDGET,
                },
                table: true,
            },
        ) {
            Err(Error::CapacityExceeded {
                requested,
                limit: 0,
            }) => requested,
            other => panic!("{other:?}"),
        };
        // the total limit admits the Hamiltonian through its counted
        // bounds, and leaves less than the observable needs
        let kept = kept_bytes(blocks.len(), 0, 1, 0) + size_of::<Action>();
        let limit = 60_000 - table_bytes(&space, &h, blocks[0].sector()) - kept;
        forget();
        let err = ftlm_within(
            &h,
            &space,
            &blocks,
            &[1.0],
            std::slice::from_ref(&many),
            &opts,
            Run {
                limits: Limits {
                    total: 60_000,
                    resident: DENSE_BUDGET,
                },
                table: true,
            },
        )
        .expect_err("refused");
        assert_eq!(
            err,
            Error::CapacityExceeded {
                requested: need,
                limit
            }
        );
        // the table of the Hamiltonian comes from the bounds before any
        // scan: nothing is compiled, and the observable is refused before
        // its compilation
        assert_eq!(
            allocations(),
            Allocations {
                conversions: 1,
                ..Allocations::default()
            }
        );
    }

    /// The contributions of a block are reserved before its samples
    /// start: when they do not fit beside the rows of the reduction and
    /// one sample, the call is refused before a sample, with the bytes
    /// needed against the total limit; one byte more and the call runs.
    #[test]
    fn the_contributions_are_admitted_before_the_samples() {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let blocks: Vec<BlockBasis> = fock_blocks(&space)[3..4].to_vec();
        let action = Action::hermitian(&space, &h, blocks[0].sector()).expect("action");
        let opts = FtlmOpts {
            samples: 2,
            krylov: 20,
            ..FtlmOpts::default()
        };
        let betas: Vec<f64> = (0..54).map(|k| k as f64 / 10.0).collect();
        let peak = sample_peak(&action, 20, Path::Basis, 54, 0).expect("peak");
        let kept = kept_bytes(blocks.len(), opts.samples, betas.len(), 0);
        let needed = table_bytes(&space, &h, blocks[0].sector()) + 2 * kept + peak;
        forget();
        let err = ftlm_within(
            &h,
            &space,
            &blocks,
            &betas,
            &[],
            &opts,
            Run {
                limits: Limits {
                    total: needed - 1,
                    resident: DENSE_BUDGET,
                },
                table: true,
            },
        )
        .expect_err("refused");
        assert_eq!(
            err,
            Error::CapacityExceeded {
                requested: needed,
                limit: needed - 1
            }
        );
        assert!(dispatched().is_empty());
        ftlm_within(
            &h,
            &space,
            &blocks,
            &betas,
            &[],
            &opts,
            Run {
                limits: Limits {
                    total: needed,
                    resident: DENSE_BUDGET,
                },
                table: true,
            },
        )
        .expect("exactly enough");
        assert_eq!(dispatched(), vec![(Path::Basis, 1)]);
    }

    /// The reduction checks its own allocations: the kept contributions,
    /// the rows, the covariance and the outputs. With a thousand inverse
    /// temperatures on a block of one state the outputs do not fit a
    /// limit that held the samples: refused after them, before the
    /// reduction.
    #[test]
    fn the_reduction_is_admitted_too() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks: Vec<BlockBasis> = fock_blocks(&space)[0..1].to_vec();
        assert_eq!(blocks[0].sector().len(), 1);
        let action = Action::hermitian(&space, &h, blocks[0].sector()).expect("action");
        let opts = FtlmOpts {
            samples: 2,
            krylov: 1,
            ..FtlmOpts::default()
        };
        let betas: Vec<f64> = (0..1000).map(|k| k as f64).collect();
        let peak = sample_peak(&action, 1, Path::Basis, 1000, 0).expect("peak");
        let kept = kept_bytes(blocks.len(), opts.samples, betas.len(), 0);
        let resident = table_bytes(&space, &h, blocks[0].sector());
        let samples = resident + 2 * kept + peak;
        let width = 3;
        let rows = opts.samples * (size_of::<Vec<f64>>() + 8 * width);
        let reduction = kept + rows + width * width * 8 + betas.len() * size_of::<Ftlm>();
        assert!(reduction > samples);
        forget();
        let err = ftlm_within(
            &h,
            &space,
            &blocks,
            &betas,
            &[],
            &opts,
            Run {
                limits: Limits {
                    total: reduction - 1,
                    resident: DENSE_BUDGET,
                },
                table: true,
            },
        )
        .expect_err("refused");
        assert_eq!(
            err,
            Error::CapacityExceeded {
                requested: reduction,
                limit: reduction - 1
            }
        );
        assert_eq!(dispatched().len(), 1);
    }

    /// The given `value` is within `1e-9` relative of `expected`.
    fn within_relative(value: f64, expected: f64, what: &str) {
        assert!(
            (value - expected).abs() <= 1e-9 * value.abs(),
            "{what}: {value} against {expected}"
        );
    }

    /// The rows path against the transition table on the 400-state
    /// sector of the ring, below `PARALLEL_ROWS` so through `over`: the
    /// sums of `ftlm` and the estimate of `ftlm_tail` are within `1e-9`
    /// relative of the table on the same start vectors.
    #[test]
    fn the_rows_path_gives_the_sums_of_the_table() {
        let (space, h, block, observables) = ring();
        let blocks = [block];
        let betas = [0.0, 1.0, 5.0];
        let opts = FtlmOpts {
            samples: 7,
            krylov: 40,
            ..FtlmOpts::default()
        };
        assert!(blocks[0].sector().len() < PARALLEL_ROWS);
        let rows = Action::within(
            &space,
            &h,
            blocks[0].sector(),
            true,
            DENSE_BUDGET,
            DENSE_BUDGET,
            false,
        )
        .expect("rows");
        assert!(!rows.rows_parallel());
        let table = ftlm_as(&h, &space, &blocks, &betas, &observables, &opts, true).expect("table");
        forget();
        let found = ftlm_as(&h, &space, &blocks, &betas, &observables, &opts, false).expect("rows");
        // through `over`: as many start vectors at a time as the budget
        // holds samples of the peak of one
        let peak = sample_peak(&rows, 40, Path::Basis, 3, 2).expect("peak");
        assert_eq!(
            dispatched(),
            vec![(Path::Basis, at_once(peak, DENSE_BUDGET))]
        );
        for (x, y) in table.iter().zip(&found) {
            within_relative(x.partition.mean, y.partition.mean, "Z");
            within_relative(x.energy.mean, y.energy.mean, "E");
            within_relative(x.entropy.mean, y.entropy.mean, "S");
            within_relative(x.heat.mean, y.heat.mean, "C");
        }

        // the tail, its threshold halfway between the two lowest dense
        // levels, far from the Ritz values
        let dense = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("dense");
        let above = [0.5 * (dense.blocks[0].evals[0] + dense.blocks[0].evals[1])];
        let reference = (table[2].emin, table[2].partition.mean);
        let tail = Tail {
            above: &above,
            reference,
            beta: 5.0,
        };
        let x = tail_as(&h, &space, &blocks, tail, &opts, true).expect("table");
        let y = tail_as(&h, &space, &blocks, tail, &opts, false).expect("rows");
        within_relative(x.mean, y.mean, "the tail");
        within_relative(x.error, y.error, "the error of the tail");
    }

    /// Above `PARALLEL_ROWS` the rows path takes the threads, and the
    /// start vectors are handled one at a time, outside the pools of
    /// `over`: the chain of 19 modes at nine fermions, 92,378 states, two
    /// random start vectors of a Krylov space of 20, within `1e-9`
    /// relative of the transition table.
    #[test]
    fn a_large_block_on_the_rows_path_handles_one_start_at_a_time() {
        let sites = 19;
        let space = Space::new(
            (0..sites)
                .map(|site| Factor::Fermion {
                    site,
                    orbital: 0,
                    spin: Spin::Up,
                })
                .collect(),
        )
        .expect("Space::new");
        let ids: Vec<FactorId> = (0..sites).map(FactorId::new).collect();
        let hop = |a: usize, b: usize| {
            Expr::new(
                Complex::ONE,
                vec![Elem::Create(ids[a]), Elem::Annihilate(ids[b])],
            )
        };
        let mut h = hop(1, 0) + hop(0, 1);
        for (i, &id) in ids.iter().enumerate().skip(1) {
            let level = Expr::new(Complex::from(0.1 * i as f64), vec![Elem::Number(id)]);
            h = h + level;
        }
        for i in 2..sites {
            h = h + hop(i, i - 1) + hop(i - 1, i);
        }
        let blocks = [BlockBasis::Fock(
            Sector::new(&space, &[Charge::NFermion(9)]).expect("sector"),
        )];
        let dim = blocks[0].sector().len();
        assert_eq!(dim, 92_378);
        assert!(dim >= PARALLEL_ROWS);
        let rows = Action::within(
            &space,
            &h,
            blocks[0].sector(),
            true,
            DENSE_BUDGET,
            DENSE_BUDGET,
            false,
        )
        .expect("rows");
        assert!(rows.rows_parallel());
        let opts = FtlmOpts {
            samples: 2,
            krylov: 20,
            ..FtlmOpts::default()
        };
        let table = ftlm_as(&h, &space, &blocks, &[2.0], &[], &opts, true).expect("table");
        forget();
        let found = ftlm_as(&h, &space, &blocks, &[2.0], &[], &opts, false).expect("rows");
        // one start vector at a time
        assert_eq!(dispatched(), vec![(Path::Basis, 1)]);
        let (x, y) = (&table[0], &found[0]);
        within_relative(x.partition.mean, y.partition.mean, "Z");
        within_relative(x.energy.mean, y.energy.mean, "E");
        within_relative(x.entropy.mean, y.entropy.mean, "S");
        within_relative(x.heat.mean, y.heat.mean, "C");
    }

    /// `ftlm` with `Start::Basis` and a Krylov space of the dimension of
    /// the structured `block` is the thermal state of its dense
    /// spectrum: the energy, the entropy and the heat at the `beta`
    /// within `1e-10`, without an error of the start vectors; the dense
    /// form of the block is never generated.
    fn full_trace(space: &Space, h: &Expr, block: &BlockBasis, beta: f64) {
        let dim = block.len();
        let reference = block.clone();
        let dense = diagonalize(
            h,
            space,
            std::slice::from_ref(&reference),
            &DiagOpts::default(),
        )
        .expect("dense");
        let evals = &dense.blocks[0].evals;
        let e0 = evals[0];
        let (mut z, mut a, mut b) = (0.0f64, 0.0f64, 0.0f64);
        for &e in evals {
            let w = (-beta * (e - e0)).exp();
            z += w;
            a += w * e;
            b += w * e * e;
        }
        let energy = a / z;
        let expected = [
            energy,
            z.ln() + beta * (energy - e0),
            beta * beta * (b / z - energy * energy),
        ];
        let found = ftlm(
            h,
            space,
            std::slice::from_ref(block),
            &[beta],
            &[],
            &FtlmOpts {
                start: Start::Basis,
                krylov: dim,
                ..FtlmOpts::default()
            },
        )
        .expect("ftlm");
        let found = &found[0];
        let got = [found.energy.mean, found.entropy.mean, found.heat.mean];
        for (what, (x, y)) in ["the energy", "the entropy", "the heat"]
            .iter()
            .zip(got.iter().zip(&expected))
        {
            assert!(
                (x - y).abs() <= 1e-10 * (1.0 + y.abs()),
                "{what}: {x} against {y}"
            );
        }
        assert_eq!(
            (found.energy.error, found.entropy.error, found.heat.error),
            (0.0, 0.0, 0.0)
        );
        if let BlockBasis::Projected(projection) = block
            && !matches!(projection.kind(), Kind::Dense(_))
        {
            assert!(
                projection.dense.get().is_none(),
                "the dense form was generated"
            );
        }
    }

    /// The full trace on the structured blocks: the momentum blocks `0`
    /// and `1` of the half-filled sector of the 6-site Hubbard ring and
    /// the small parity blocks of the 5-site ring, with `Start::Basis`
    /// and a Krylov space of the dimension of the block, against the
    /// dense spectrum.
    #[test]
    fn the_full_trace_on_the_structured_blocks() {
        let sites = 6;
        let model = hubbard_ring(sites, 1.0, 4.0, 2.0);
        let (space, h) = (&model.space, &model.hamiltonian);
        let half = Sector::new(space, &[Charge::NUp(3), Charge::NDown(3)]).expect("sector");
        let translation =
            Translation::new(space, &half, &ring_translation(&model, sites)).expect("translation");
        for k in [0usize, 1] {
            let block = BlockBasis::Projected(translation.projection(k).expect("projection"));
            full_trace(space, h, &block, 5.0);
        }
        let five = hubbard_ring(5, 1.0, 4.0, 2.0);
        for block in structured(
            build_blocks(
                &five.space,
                &five.hamiltonian,
                &ring_symmetries(&five, 5),
                &[Method::Numbers, Method::Involution],
            )
            .expect("blocks"),
        ) {
            if block.len() <= 20 {
                full_trace(&five.space, &five.hamiltonian, &block, 5.0);
            }
        }
    }

    /// Whether every estimate of `a` is within `tolerance` of that of
    /// `b`, relatively: the means and the errors of the partition
    /// function, the energy, the entropy and the heat.
    fn relatively(a: &Ftlm, b: &Ftlm, tolerance: f64) {
        let pairs = [
            ("the partition function", &a.partition, &b.partition),
            ("the energy", &a.energy, &b.energy),
            ("the entropy", &a.entropy, &b.entropy),
            ("the heat", &a.heat, &b.heat),
        ];
        for (what, x, y) in pairs {
            assert!(
                (x.mean - y.mean).abs() <= tolerance * y.mean.abs(),
                "{what}: {} against {}",
                x.mean,
                y.mean
            );
            assert!(
                (x.error - y.error).abs() <= tolerance * y.error.abs(),
                "the error of {what}: {} against {}",
                x.error,
                y.error
            );
        }
    }

    /// `ftlm` with `Start::Basis` and a Krylov space of the dimension of
    /// the block on the singlets of `(2, 2)` on the ring of 5 sites, a
    /// block of 50 states that keeps a dense transform: the partition
    /// function, the energy, the entropy and the heat are those of the
    /// dense `ThermalState` within `1e-10`, the errors zero.
    #[test]
    fn the_full_trace_on_a_dense_block() {
        let sites = 5;
        let model = hubbard_ring(sites, 1.0, 4.0, 2.0);
        let (space, h) = (&model.space, &model.hamiltonian);
        // `C(5, 2)^2 - C(5, 3) C(5, 1) = 50` singlets in the 100 states of `(2, 2)`
        let block = build_blocks(
            space,
            h,
            &ring_symmetries(&model, sites),
            &[Method::Numbers, Method::Su2],
        )
        .expect("blocks")
        .into_iter()
        .find(|block| {
            matches!(
                block,
                BlockBasis::Projected(projection)
                    if matches!(projection.kind(), Kind::Dense(_))
                        && projection.from().len() == 100
                        && block.len() == 50
            )
        })
        .expect("the singlets of (2, 2)");
        let beta = 5.0;
        let dim = block.len();
        let reference = block.clone();
        let dense = diagonalize(
            h,
            space,
            std::slice::from_ref(&reference),
            &DiagOpts::default(),
        )
        .expect("dense");
        let state = ThermalState::new(dense, beta).expect("state");
        let z = state.shifted_partition_function();
        let energy = state.expectation(h).expect("<H>").re;
        let second: f64 = state
            .weights(0)
            .iter()
            .zip(&state.diagonalized().blocks[0].evals)
            .map(|(w, e)| w * e * e)
            .sum::<f64>()
            / z;
        let expected = [
            z,
            energy,
            z.ln() + beta * (energy - state.energy_min()),
            beta * beta * (second - energy * energy),
        ];
        let found = ftlm(
            h,
            space,
            std::slice::from_ref(&block),
            &[beta],
            &[],
            &FtlmOpts {
                start: Start::Basis,
                krylov: dim,
                ..FtlmOpts::default()
            },
        )
        .expect("ftlm");
        let found = &found[0];
        let got = [
            found.partition.mean,
            found.energy.mean,
            found.entropy.mean,
            found.heat.mean,
        ];
        for (what, (x, y)) in [
            "the partition function",
            "the energy",
            "the entropy",
            "the heat",
        ]
        .iter()
        .zip(got.iter().zip(&expected))
        {
            assert!(
                (x - y).abs() <= 1e-10 * (1.0 + y.abs()),
                "{what}: {x} against {y}"
            );
        }
        assert_eq!(
            (
                found.partition.error,
                found.energy.error,
                found.entropy.error,
                found.heat.error,
            ),
            (0.0, 0.0, 0.0, 0.0)
        );
    }

    /// On a block that keeps a dense transform the online `T^dag O T`
    /// and the block assembled by `assemble_projected` give the same
    /// traces: `contribute` with a Krylov space of 40 vectors from the
    /// same start vectors of the block, three pseudo-random ones and
    /// three basis ones, by the stored basis and by the free recurrence;
    /// the shift and every trace within `1e-10` of each other,
    /// relatively, for the traces of the Hamiltonian and of `n_0`, a
    /// trace below `1e-12` of the largest trace of its start vector
    /// absolutely, the rounding of a trace of `1e-10`. On the
    /// singlets and the triplets of `(3, 3)` on the 6-site ring, on the
    /// largest block of `S^2` with the translation and on the largest one
    /// of the spin inversion with it: the comparison stays inside one
    /// decomposition, a block of `SU(2)` and a block of the parity or of
    /// the momentum do not share their start vectors.
    #[test]
    fn the_online_compression_is_the_assembled_block() {
        let sites = 6;
        let model = hubbard_ring(sites, 1.0, 4.0, 2.0);
        let (space, h) = (&model.space, &model.hamiltonian);
        let symmetries = ring_symmetries(&model, sites);
        let n0 = Expr::new(Complex::ONE, vec![Elem::Number(model.mode(0, Spin::Up))]);
        let dense_of = |methods: &[Method]| -> Vec<BlockBasis> {
            build_blocks(space, h, &symmetries, methods)
                .expect("blocks")
                .into_iter()
                .filter(|block| {
                    matches!(
                        block,
                        BlockBasis::Projected(projection)
                            if matches!(projection.kind(), Kind::Dense(_))
                                && projection.from().len() == 400
                                && !projection.is_empty()
                    )
                })
                .collect()
        };
        // `C(6, 3)^2 - C(6, 4) C(6, 2) = 175` singlets and 189 triplets
        // in the 400 states of `(3, 3)`
        let spin = dense_of(&[Method::Numbers, Method::Su2]);
        let of = |dimension: usize| -> BlockBasis {
            spin.iter()
                .find(|block| block.len() == dimension)
                .cloned()
                .unwrap_or_else(|| panic!("the block of {dimension} states"))
        };
        let largest = |methods: &[Method]| -> BlockBasis {
            dense_of(methods)
                .into_iter()
                .max_by_key(|block| block.len())
                .unwrap_or_else(|| panic!("a block of {methods:?}"))
        };
        let chosen: Vec<(&str, BlockBasis)> = vec![
            ("the singlets", of(175)),
            ("the triplets", of(189)),
            (
                "S^2 with the translation",
                largest(&[Method::Numbers, Method::Su2, Method::Translation]),
            ),
            (
                "the inversion with the translation",
                largest(&[Method::Numbers, Method::Involution, Method::Translation]),
            ),
        ];
        let (krylov, betas) = (40usize, [0.5, 5.0]);
        for (name, block) in &chosen {
            assert!(block.len() >= 20, "{name}: {} states", block.len());
            let reference = block.clone();
            let assembled = h
                .assemble_projected(space, &reference, &reference, 0.0)
                .expect("assembled");
            let assembled_n0 = n0
                .assemble_projected(space, &reference, &reference, 0.0)
                .expect("assembled");
            let online = Action::on_block(space, h, block, true).expect("online");
            assert!(matches!(online, Action::Transformed { .. }), "{name}");
            let online_n0 = Action::on_block(space, &n0, block, true).expect("online");
            let table = Action::of_matrix(&assembled).expect("table");
            let table_n0 = Action::of_matrix(&assembled_n0).expect("table");
            let dim = block.len();
            let mut starts: Vec<Vec<Complex>> = (0..3)
                .map(|i| start_of(Start::Random, dim, 0x1234_5678, 0, i))
                .collect();
            starts.extend((0..3).map(|i| start_of(Start::Basis, dim, 0, 0, i)));
            for path in [Path::Basis, Path::Free] {
                for (i, start) in starts.iter().enumerate() {
                    let a = contribute(
                        &online,
                        std::slice::from_ref(&online_n0),
                        start,
                        krylov.min(dim),
                        &betas,
                        path,
                    )
                    .expect("contribute");
                    let b = contribute(
                        &table,
                        std::slice::from_ref(&table_n0),
                        start,
                        krylov.min(dim),
                        &betas,
                        path,
                    )
                    .expect("contribute");
                    let what = format!("{name}, {path:?}, the start {i}");
                    assert!(
                        (a.shift - b.shift).abs() <= 1e-10 * b.shift.abs(),
                        "{what}: the shift {} against {}",
                        a.shift,
                        b.shift
                    );
                    assert_eq!(a.rows.len(), b.rows.len(), "{what}");
                    // a trace is compared relatively, and below the
                    // rounding of the recurrence absolutely: `1e-12` of
                    // the largest trace of the start vector. A basis
                    // vector with little weight on the low states gives
                    // traces of `1e-10` at `beta = 5`, sums rounded like
                    // the quantities of order one the recurrence handles
                    let largest = b.rows.iter().flatten().fold(0.0f64, |m, &x| m.max(x.abs()));
                    let floor = 1e-12 * largest;
                    for (beta, (ra, rb)) in a.rows.iter().zip(&b.rows).enumerate() {
                        assert_eq!(ra.len(), rb.len(), "{what}");
                        for (k, (xa, xb)) in ra.iter().zip(rb).enumerate() {
                            assert!(
                                (xa - xb).abs() <= 1e-10 * xb.abs() + floor,
                                "{what}, the row {beta}, the trace {k}: {xa} against {xb}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The model of the shards: the 4-site Hubbard chain and the sectors
    /// of 1, 2 and 3 particles, of 8, 28 and 56 states.
    fn chain_of_shards() -> (Space, Expr, Vec<BlockBasis>) {
        let (space, h) = hubbard(4, 1.0, 4.0, 2.0);
        let blocks: Vec<BlockBasis> = (1..=3)
            .map(|n| BlockBasis::Fock(Sector::new(&space, &[Charge::NFermion(n)]).expect("sector")))
            .collect();
        assert_eq!(
            blocks.iter().map(BlockBasis::len).collect::<Vec<_>>(),
            [8, 28, 56]
        );
        (space, h, blocks)
    }

    /// The parts of the shards `0..count` of `count` of a call.
    fn parts_of(
        h: &Expr,
        space: &Space,
        blocks: &[BlockBasis],
        betas: &[f64],
        observables: &[Expr],
        opts: &FtlmOpts,
        count: usize,
    ) -> Vec<FtlmPart> {
        (0..count)
            .map(|index| {
                ftlm_part(
                    h,
                    space,
                    blocks,
                    betas,
                    observables,
                    opts,
                    Shard::new(index, count).expect("shard"),
                )
                .expect("part")
            })
            .collect()
    }

    /// The shards of the samples merge into the whole: the estimate of
    /// `ftlm_merge` over the parts of every shard is that of `ftlm`,
    /// every field equal, for random starts of 7 samples in a Krylov
    /// space of the dimension of the blocks and for basis starts, over
    /// one, two, three and seventeen shards, the parts handed over in
    /// another order, and the parts through a JSON round trip; in the
    /// data spliced back every start vector of every block comes once,
    /// by its number. One block of four start vectors in two shards: the
    /// four come once each. Parts without a start vector merge with the
    /// others into the whole, alone one is refused: the start vectors
    /// are missing.
    #[test]
    fn the_shards_of_the_samples_merge_into_the_whole() {
        let (space, h, blocks) = chain_of_shards();
        let betas = [0.5, 5.0];
        let observables = [number(&space)];
        // random starts: 7 samples, a Krylov space of the dimension of every block
        let random = FtlmOpts {
            samples: 7,
            krylov: 56,
            ..FtlmOpts::default()
        };
        // basis starts: the 8, 28 and 56 unit vectors of the blocks
        let basis = FtlmOpts {
            start: Start::Basis,
            krylov: 10,
            ..FtlmOpts::default()
        };
        for opts in [&random, &basis] {
            let whole = ftlm(&h, &space, &blocks, &betas, &observables, opts).expect("whole");
            for count in [1usize, 2, 3, 17] {
                let parts = parts_of(&h, &space, &blocks, &betas, &observables, opts, count);
                // the data spliced back: every start vector of every
                // block once, by its number
                let gathered = gather(&parts).expect("gathered");
                let counts: Vec<usize> = gathered
                    .blocks
                    .iter()
                    .map(|(block, samples)| {
                        assert_eq!(samples.len(), block.count);
                        assert_eq!(
                            samples.iter().map(|sample| sample.i).collect::<Vec<_>>(),
                            (0..block.count).collect::<Vec<_>>()
                        );
                        block.count
                    })
                    .collect();
                // the numbers of the start vectors of the blocks: the
                // samples of a random start, the states of the block for
                // a basis start
                let expected = match opts.start {
                    Start::Random => vec![opts.samples; blocks.len()],
                    Start::Basis => blocks.iter().map(BlockBasis::len).collect(),
                };
                assert_eq!(counts, expected);
                assert_eq!(
                    ftlm_merge(&parts).expect("merge"),
                    whole,
                    "{:?}, {count} shards",
                    opts.start
                );
                // the parts in another order
                let mut shuffled = parts.clone();
                shuffled.reverse();
                assert_eq!(ftlm_merge(&shuffled).expect("merge"), whole);
                // through JSON and back: `serde_json`, without its
                // `float_roundtrip` feature, parses a double one ulp off at
                // times, so the parts read back agree to the rounding and
                // their estimate within `1e-12`, not bit for bit
                let back: Vec<FtlmPart> = shuffled
                    .iter()
                    .map(|part| {
                        serde_json::from_str(&serde_json::to_string(part).expect("json"))
                            .expect("back")
                    })
                    .collect();
                for (one, other) in back.iter().zip(&shuffled) {
                    part_to_the_rounding(one, other);
                }
                let merged = ftlm_merge(&back).expect("merge");
                assert_eq!(merged.len(), whole.len());
                for (one, other) in merged.iter().zip(&whole) {
                    estimate_to_the_rounding(one, other);
                }
            }
        }
        // one block of four start vectors in two shards
        let opts = FtlmOpts {
            samples: 4,
            krylov: 6,
            ..FtlmOpts::default()
        };
        let one = &blocks[..1];
        let two = parts_of(&h, &space, one, &betas, &observables, &opts, 2);
        assert_eq!(
            two.iter()
                .map(|part| part.samples.len())
                .collect::<Vec<_>>(),
            [2, 2]
        );
        let gathered = gather(&two).expect("gathered");
        assert_eq!(gathered.blocks.len(), 1);
        assert_eq!(
            gathered.blocks[0]
                .1
                .iter()
                .map(|sample| (sample.b, sample.i))
                .collect::<Vec<_>>(),
            [(0, 0), (0, 1), (0, 2), (0, 3)]
        );
        // seventeen shards of the same block: four with a start vector,
        // thirteen without
        let whole = ftlm(&h, &space, one, &betas, &observables, &opts).expect("whole");
        let all = parts_of(&h, &space, one, &betas, &observables, &opts, 17);
        let full: Vec<FtlmPart> = all
            .iter()
            .filter(|part| !part.samples.is_empty())
            .cloned()
            .collect();
        assert_eq!((all.len(), full.len()), (17, 4));
        assert_eq!(ftlm_merge(&all).expect("merge"), whole);
        assert_eq!(ftlm_merge(&full).expect("merge"), whole);
        match ftlm_merge(std::slice::from_ref(&all[4])) {
            Err(Error::InvalidInput(message)) => assert!(
                message
                    .contains("the block 0 misses 4 of its 4 start vectors, none of them is here"),
                "{message}"
            ),
            other => panic!("{other:?}"),
        }
        // a shard of an input without a state: nothing to sum
        let nothing =
            ftlm_part(&h, &space, &[], &betas, &observables, &opts, Shard::whole()).expect("part");
        assert!(nothing.blocks.is_empty() && nothing.samples.is_empty());
        match ftlm_merge(std::slice::from_ref(&nothing)) {
            Err(Error::InvalidInput(message)) => {
                assert!(message.contains("hold no state"), "{message}")
            }
            other => panic!("{other:?}"),
        }
    }

    /// A shard keeps the representation of the whole run. The two
    /// sectors of `S_z = 1` and `S_z = -1` of the 4-site chain, of 28
    /// states each, with limits that hold the transition table of the
    /// second when the block stands alone, but not after the
    /// contributions of the 16 start vectors of the first: the whole run
    /// refuses the table of the second block, as `Action::table_under`
    /// tells under its allowance, and takes the rows path; the second of
    /// two shards holds half of those contributions and its own
    /// allowance would hold the table: it takes the rows path too, as
    /// many adjoints compiled as the whole run, and the parts merge to
    /// the estimate of the whole, bit for bit. The second block alone
    /// under the same limits keeps its table.
    #[test]
    fn the_shards_keep_the_representation_of_the_whole_run() {
        let (space, h, _) = chain_of_shards();
        // the two sectors of 28 states, `S_z = 1` and `S_z = -1`
        let two: Vec<BlockBasis> = fock_blocks(&space)
            .into_iter()
            .filter(|block| block.len() == 28)
            .take(2)
            .collect();
        assert_eq!(two.len(), 2);
        let mut sectors = Vec::new();
        for basis in &two {
            let BlockBasis::Fock(sector) = basis else {
                panic!("a Fock block");
            };
            sectors.push(sector);
        }
        let betas = [0.5];
        let observables = [];
        let opts = FtlmOpts {
            samples: 16,
            krylov: 2,
            ..FtlmOpts::default()
        };
        // the smallest peak allowance the transition table of the block
        // fits
        let (mut low, mut high) = (0usize, 1 << 20);
        while high - low > 1 {
            let middle = (low + high) / 2;
            if Action::table_under(&space, &h, sectors[1], middle, DENSE_BUDGET).expect("under") {
                high = middle;
            } else {
                low = middle;
            }
        }
        let table = high;
        let per = per_sample(betas.len(), observables.len()).expect("bytes");
        let records = size_of::<(usize, bool, Vec<Contribution>)>() * two.len();
        // the whole run before the second block: the records of the
        // blocks and the contributions of the first
        let before = records + 16 * per;
        let limits = Limits {
            total: before + table - 1,
            resident: DENSE_BUDGET,
        };
        // the adjoints the whole run builds, one per block that takes the
        // rows path: a block whose table its allowance before the block
        // does not hold
        let decided = (0..two.len())
            .filter(|&b| {
                !Action::table_under(
                    &space,
                    &h,
                    sectors[b],
                    limits.total - records - b * 16 * per,
                    DENSE_BUDGET,
                )
                .expect("under")
            })
            .count();
        assert!(
            !Action::table_under(&space, &h, sectors[1], limits.total - before, DENSE_BUDGET)
                .expect("under"),
            "the whole run refuses the table of the second block"
        );
        // the second shard holds 8 of the 16 start vectors of the first
        // block: its own allowance before the second block holds the table
        let kept = (size_of::<Manifest>() + size_of::<(usize, Progression, Vec<Contribution>)>())
            * two.len()
            + betas.len() * size_of::<f64>()
            + 8 * per;
        assert!(
            Action::table_under(&space, &h, sectors[1], limits.total - kept, DENSE_BUDGET)
                .expect("under"),
            "the allowance of the shard holds the table"
        );
        forget_allocations();
        let whole = ftlm_within(
            &h,
            &space,
            &two,
            &betas,
            &observables,
            &opts,
            Run {
                limits,
                table: true,
            },
        )
        .expect("whole");
        let adjoints = allocations().adjoints;
        assert_eq!(adjoints, decided, "the whole run");
        let call = Call {
            h: &h,
            space: &space,
            betas: &betas,
            observables: &observables,
            opts: &opts,
            limits,
            table: true,
        };
        let mut parts = Vec::new();
        for index in 0..2 {
            forget_allocations();
            parts.push(
                part_within(&call, &two, Shard::new(index, 2).expect("shard")).expect("part"),
            );
            assert_eq!(allocations().adjoints, adjoints, "the shard {index}");
        }
        assert_eq!(ftlm_merge(&parts).expect("merge"), whole);
        // the second block alone under the same limits keeps its table
        forget_allocations();
        let _ = ftlm_within(
            &h,
            &space,
            std::slice::from_ref(&two[1]),
            &betas,
            &observables,
            &opts,
            Run {
                limits,
                table: true,
            },
        )
        .expect("alone");
        assert_eq!(allocations().adjoints, 0, "the block alone");
    }

    /// `ftlm_merge` refuses what it cannot take and tells what is wrong;
    /// `ftlm_part` refuses a shard built through its fields, without
    /// shards or with an index beyond their number; a part read back from
    /// JSON goes through the same checks.
    #[test]
    fn merge_refuses_what_it_cannot_take() {
        let (space, h, blocks) = chain_of_shards();
        let betas = [0.5, 5.0];
        let observables = [number(&space)];
        let opts = FtlmOpts {
            samples: 4,
            krylov: 6,
            ..FtlmOpts::default()
        };
        let whole = ftlm(&h, &space, &blocks, &betas, &observables, &opts).expect("whole");
        let parts = parts_of(&h, &space, &blocks, &betas, &observables, &opts, 2);
        assert_eq!(ftlm_merge(&parts).expect("merge"), whole);
        let refused = |parts: &[FtlmPart], told: &str| match ftlm_merge(parts) {
            Err(Error::InvalidInput(message)) => {
                assert!(message.contains(told), "{message} does not tell \"{told}\"")
            }
            other => panic!("\"{told}\": {other:?}"),
        };
        let shard = |index: usize, count: usize| Shard::new(index, count).expect("shard");
        // no part at all
        refused(&[], "no part to merge");
        // other inverse temperatures
        let other = ftlm_part(
            &h,
            &space,
            &blocks,
            &[0.5, 4.0],
            &observables,
            &opts,
            shard(1, 2),
        )
        .expect("part");
        refused(&[parts[0].clone(), other], "other inverse temperatures");
        // other blocks: one missing, one of another dimension
        let short = ftlm_part(
            &h,
            &space,
            &blocks[..2],
            &betas,
            &observables,
            &opts,
            shard(1, 2),
        )
        .expect("part");
        refused(&[parts[0].clone(), short], "2 blocks against 3");
        let mut resized = parts[1].clone();
        resized.blocks[0].dim += 1;
        refused(
            &[parts[0].clone(), resized],
            "the block 0 of 9 states, 4 start vectors of Random against 8, 4 and Random",
        );
        // the same shard twice, another number of shards
        refused(
            &[parts[0].clone(), parts[0].clone()],
            "the part 1 is the shard 0 of 2 a second time",
        );
        let of_three = ftlm_part(
            &h,
            &space,
            &blocks,
            &betas,
            &observables,
            &opts,
            shard(1, 3),
        )
        .expect("part");
        refused(
            &[parts[0].clone(), of_three],
            "the part 1 is one of 3 shards, the first part of 2",
        );
        // another kind of start with the same dimensions and numbers: the
        // block of 4 states of the two-site chain
        let (two, h_two) = hubbard(2, 0.5, 1.0, 0.0);
        let one = [BlockBasis::Fock(
            Sector::new(&two, &[Charge::NFermion(1)]).expect("sector"),
        )];
        assert_eq!(one[0].len(), 4);
        let sampled = FtlmOpts {
            samples: 4,
            krylov: 4,
            ..opts.clone()
        };
        let units = FtlmOpts {
            start: Start::Basis,
            krylov: 4,
            ..opts.clone()
        };
        let random = ftlm_part(
            &h_two,
            &two,
            &one,
            &betas,
            &[number(&two)],
            &sampled,
            shard(0, 2),
        )
        .expect("part");
        let basis = ftlm_part(
            &h_two,
            &two,
            &one,
            &betas,
            &[number(&two)],
            &units,
            shard(1, 2),
        )
        .expect("part");
        refused(
            &[random, basis],
            "the block 0 of 4 states, 4 start vectors of Basis against 4, 4 and Random",
        );
        // a shard missing: half of the start vectors of every block
        refused(
            std::slice::from_ref(&parts[0]),
            "the block 0 misses 2 of its 4 start vectors, the numbers [1, 3]",
        );
        // a whole block absent: eight shards of two blocks, the first
        // holds one start vector of the block 0 and none of the block 1
        let eight = parts_of(&h, &space, &blocks[..2], &betas, &observables, &opts, 8);
        assert_eq!(
            eight[0]
                .samples
                .iter()
                .map(|sample| (sample.b, sample.i))
                .collect::<Vec<_>>(),
            [(0, 0)]
        );
        refused(
            std::slice::from_ref(&eight[0]),
            "the block 0 misses 3 of its 4 start vectors, the numbers [1, 2, 3], the block 1 misses 4 of its 4 start vectors, none of them is here",
        );
        // traces: a row missing, a number missing, one that is not finite
        let mut cropped = parts[0].clone();
        cropped.samples[0].contribution.rows.pop();
        refused(
            &[cropped, parts[1].clone()],
            "the block 0 with 1 rows of traces for 2 inverse temperatures",
        );
        let mut narrowed = parts[0].clone();
        narrowed.samples[0].contribution.rows[0].pop();
        refused(
            &[narrowed, parts[1].clone()],
            "the block 0 with a trace of 3 numbers for 1 observables",
        );
        let mut loose = parts[0].clone();
        loose.samples[0].contribution.rows[0][0] = f64::NAN;
        refused(
            &[loose, parts[1].clone()],
            "the block 0 with a trace that is not finite",
        );
        // start vectors outside the list of the blocks, beyond their
        // number, not of the shard, out of order
        let last = parts[0].samples.len() - 1;
        let mut beyond = parts[0].clone();
        beyond.samples[last].b = blocks.len();
        refused(
            &[beyond, parts[1].clone()],
            "a sample of the block 3, the input has 3 blocks",
        );
        let mut extra = parts[0].clone();
        let k = extra
            .samples
            .iter()
            .position(|sample| sample.b == 0 && sample.i == 2)
            .expect("the start vector 2 of the block 0");
        extra.samples[k].i = 4;
        refused(
            &[extra, parts[1].clone()],
            "the start vector 4 of the block 0, which has 4",
        );
        let mut alien = parts[0].clone();
        alien.samples[0].i += 1;
        refused(
            &[alien, parts[1].clone()],
            "the start vector 1 of the block 0, not one of its own",
        );
        let mut twice = parts[0].clone();
        twice.samples.push(twice.samples[0].clone());
        refused(
            &[twice, parts[1].clone()],
            "not in the order of the blocks and of the start vectors",
        );
        // a shard without shards or beyond their number, by its fields
        for shard in [Shard { index: 0, count: 0 }, Shard { index: 3, count: 2 }] {
            match ftlm_part(&h, &space, &blocks, &betas, &observables, &opts, shard) {
                Err(Error::InvalidInput(message)) => assert!(
                    message.contains(&format!(
                        "the shard {} of {} shards",
                        shard.index, shard.count
                    )),
                    "{message}"
                ),
                other => panic!("{other:?}"),
            }
        }
        // through JSON: a shard without shards, a start vector of another
        // shard, a manifest of other numbers, a row missing
        let json = serde_json::to_value(&parts[0]).expect("json");
        let back =
            |bad: serde_json::Value| -> FtlmPart { serde_json::from_value(bad).expect("back") };
        let mut bad = json.clone();
        bad["shard"]["count"] = serde_json::json!(0);
        refused(
            &[back(bad), parts[1].clone()],
            "the part 0 is the shard 0 of 0 shards",
        );
        let mut bad = json.clone();
        bad["samples"][0]["i"] = serde_json::json!(1);
        refused(&[back(bad), parts[1].clone()], "not one of its own");
        let mut bad = json.clone();
        bad["blocks"][0]["count"] = serde_json::json!(5);
        refused(
            &[back(bad), parts[1].clone()],
            "the block 0 of 8 states, 4 start vectors of Random against 8, 5 and Random",
        );
        let mut bad = json.clone();
        bad["samples"][0]["rows"] = serde_json::json!([[0.0, 0.0, 0.0, 0.0]]);
        refused(
            &[back(bad), parts[1].clone()],
            "with 1 rows of traces for 2 inverse temperatures",
        );
    }

    /// On projected blocks the shards give the whole, bit for bit: a
    /// momentum block of `(3, 3)` on the 6-site ring held as orbits, the
    /// singlets of the same sector held as a dense transform, and the
    /// Fock sector `(3, 2)`; random starts of 6 samples, a Krylov space
    /// of 12 vectors, two inverse temperatures and `n_0` as the
    /// observable, in three shards.
    #[test]
    fn the_shards_of_projected_blocks_are_the_whole() {
        let sites = 6;
        let model = hubbard_ring(sites, 1.0, 4.0, 2.0);
        let (space, h) = (&model.space, &model.hamiltonian);
        let symmetries = ring_symmetries(&model, sites);
        let half = Sector::new(space, &[Charge::NUp(3), Charge::NDown(3)]).expect("sector");
        let momentum =
            Translation::new(space, &half, &ring_translation(&model, sites)).expect("translation");
        let singlets =
            build_blocks(space, h, &symmetries, &[Method::Numbers, Method::Su2]).expect("blocks");
        let blocks = vec![
            BlockBasis::Fock(
                Sector::new(space, &[Charge::NUp(3), Charge::NDown(2)]).expect("sector"),
            ),
            BlockBasis::Projected(momentum.projection(1).expect("projection")),
            singlets
                .iter()
                .find(|block| block.len() == 175)
                .cloned()
                .expect("the singlets"),
        ];
        let n0 = Expr::new(Complex::ONE, vec![Elem::Number(model.mode(0, Spin::Up))]);
        let betas = [0.5, 5.0];
        let opts = FtlmOpts {
            samples: 6,
            krylov: 12,
            ..FtlmOpts::default()
        };
        let whole =
            ftlm(h, space, &blocks, &betas, std::slice::from_ref(&n0), &opts).expect("whole");
        let parts = parts_of(
            h,
            space,
            &blocks,
            &betas,
            std::slice::from_ref(&n0),
            &opts,
            3,
        );
        assert_eq!(ftlm_merge(&parts).expect("merge"), whole);
    }

    /// Two parts of the same run whose numbers differ by the rounding
    /// only, a part and its copy through JSON: the shard, the inverse
    /// temperatures, the manifest and the numbers of the start vectors
    /// equal, every Ritz value and every trace within four ulps of the
    /// other.
    fn part_to_the_rounding(one: &FtlmPart, other: &FtlmPart) {
        assert_eq!(
            (one.shard, &one.betas, one.observables, &one.blocks),
            (other.shard, &other.betas, other.observables, &other.blocks)
        );
        assert_eq!(one.samples.len(), other.samples.len());
        for (a, b) in one.samples.iter().zip(&other.samples) {
            assert_eq!((a.b, a.i), (b.b, b.i));
            let (x, y) = (&a.contribution, &b.contribution);
            assert!(
                (x.shift - y.shift).abs() <= 4.0 * f64::EPSILON * y.shift.abs(),
                "{} against {}",
                x.shift,
                y.shift
            );
            assert_eq!(
                (x.rows.len(), x.rows.first().map(Vec::len)),
                (y.rows.len(), y.rows.first().map(Vec::len))
            );
            for (ra, rb) in x.rows.iter().zip(&y.rows) {
                assert_eq!(ra.len(), rb.len());
                for (p, q) in ra.iter().zip(rb) {
                    assert!(
                        (p - q).abs() <= 4.0 * f64::EPSILON * q.abs(),
                        "{p} against {q}"
                    );
                }
            }
        }
    }

    /// Two estimates of the same run whose samples differ by the
    /// rounding only: the means and the errors of every quantity within
    /// `1e-12` of the other, beside the mean of the quantity.
    fn estimate_to_the_rounding(one: &Ftlm, other: &Ftlm) {
        assert_eq!(one.free.is_some(), other.free.is_some());
        assert_eq!(one.observables.len(), other.observables.len());
        let mut pairs = vec![
            (&one.partition, &other.partition),
            (&one.energy, &other.energy),
            (&one.entropy, &other.entropy),
            (&one.heat, &other.heat),
        ];
        for (x, y) in one.free.iter().zip(&other.free) {
            pairs.push((x, y));
        }
        for (x, y) in one.observables.iter().zip(&other.observables) {
            pairs.push((x, y));
        }
        for (x, y) in pairs {
            let room = 1e-12 * (1.0 + y.mean.abs());
            assert!((x.mean - y.mean).abs() <= room, "{x:?} against {y:?}");
            assert!((x.error - y.error).abs() <= room, "{x:?} against {y:?}");
        }
    }
}
