//
// Project : RustED (风荷)
// File    : src/stochastic/ftlm.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the finite-temperature Lanczos method: thermodynamic sums
//           and expectation values from start vectors in every block
//

use std::mem::size_of;

#[cfg(test)]
use std::cell::RefCell;

use fir::complex::Complex;

use crate::basis::Space;
use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::ops::{Action, Expr};
use crate::rng::Noise;
use crate::shard::Shard;

use crate::budget::DENSE_BUDGET;

use crate::iterative::{tridiagonalize, tridiagonalize_free};
use crate::rng::mixed;

use super::{Held, Limits, Path};

use super::{over, path, sample_peak, small_problem, uncountable};

#[cfg(test)]
use super::block::at_once;

use super::ftlm_shard::Source;

#[cfg(test)]
thread_local! {
    /// The path and the number of samples at a time of every block whose
    /// samples were started, in order, for the tests of the admission.
    pub(super) static DISPATCHED: RefCell<Vec<(Path, usize)>> = const { RefCell::new(Vec::new()) };
}

/// The samples of a run that was not cut, in the order of the blocks.
struct Data<'a>(&'a [(usize, bool, Vec<Contribution>)]);

/// The start vectors of the finite-temperature Lanczos method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartKind {
    /// Pseudo-random unit vectors from the generator of the seed, of
    /// zero mean and the same covariance in every direction: the
    /// estimates carry their standard errors. `ftlm` draws them uniform
    /// in the cube and normalizes, `ltlm` and `canonical_tpq` take
    /// isotropic Gaussian ones.
    Random,

    /// The unit basis vectors of every block, in order: no sampling, the
    /// standard errors are zero and `samples` is ignored.
    Basis,
}

/// The options of the finite-temperature Lanczos method.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FtlmOpts {
    /// Start vectors per block, ignored for `StartKind::Basis`: at least two
    /// for `StartKind::Random`, whose standard errors need them.
    pub samples: usize,

    /// Largest Krylov dimension per start vector, the dimension of the
    /// block at most: the exponentials of the Hamiltonian are exact for
    /// the dimension on the path that keeps the Krylov bases.
    pub krylov: usize,

    /// The start vectors.
    pub start: StartKind,

    /// Seed of the pseudo-random generator of `StartKind::Random`.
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
            start: StartKind::Random,
            seed: 0x2545_F491_4F6C_DD1D,
            budget: DENSE_BUDGET,
        }
    }
}

/// An estimate and its standard error.
#[derive(Clone, Debug, PartialEq)]
pub struct SampleEstimate {
    /// The estimate.
    pub mean: f64,

    /// The standard error, the sampling error of the start vectors: zero
    /// for `StartKind::Basis`. It does not cover the error of a Krylov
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
    pub partition: SampleEstimate,

    /// The internal energy `E = -d ln Z / d beta`.
    pub energy: SampleEstimate,

    /// The free energy `F = -ln Z / beta`; `None` at `beta = 0`.
    pub free: Option<SampleEstimate>,

    /// The entropy `S = ln Z + beta E`, in units of `k_B`.
    pub entropy: SampleEstimate,

    /// The heat capacity `C = beta^2 (<E^2> - <E>^2)`, in units of
    /// `k_B`.
    pub heat: SampleEstimate,

    /// `<O>` of every observable, in the order they are given.
    pub observables: Vec<SampleEstimate>,
}

/// What one start vector `r` adds to the traces, per inverse
/// temperature: `<r| e^{-beta (H - shift)} |r>`, the first two moments of
/// the shifted energy and `<r| O e^{-beta (H - shift)} |r>` per
/// observable, `shift` the lowest Ritz value of the vector.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Contribution {
    /// The lowest Ritz value of the start vector.
    pub(super) shift: f64,

    /// The traces of one inverse temperature per row: the partition
    /// function, the first and the second moment of the energy, then the
    /// observables.
    pub(super) rows: Vec<Vec<f64>>,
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

/// The way a call is run: within the `limits` of the whole call, with
/// the transition-table representation refused when `table` is false.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Run {
    /// The limits of the whole call.
    pub(super) limits: Limits,

    /// Whether the transition-table representation may be chosen.
    pub(super) table: bool,
}

/// The inputs of a call as its blocks are taken one by one.
#[derive(Clone, Copy)]
pub(super) struct Call<'a> {
    /// The Hamiltonian.
    pub(super) h: &'a Expr,

    /// The space.
    pub(super) space: &'a Space,

    /// The inverse temperatures.
    pub(super) betas: &'a [f64],

    /// The observables.
    pub(super) observables: &'a [Expr],

    /// The options.
    pub(super) opts: &'a FtlmOpts,

    /// The limits of the whole call.
    pub(super) limits: Limits,

    /// Whether the transition-table representation may be chosen.
    pub(super) table: bool,
}

/// The start vectors of a block a run takes: the numbers
/// `first + k * step`, `k = 0..count`, among those of the block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Progression {
    /// The smallest number taken.
    first: usize,

    /// The step from one number taken to the next.
    step: usize,

    /// The number of the start vectors taken.
    pub(super) count: usize,
}

impl Progression {
    /// The `k`-th number taken.
    pub(super) fn at(&self, k: usize) -> usize {
        self.first + k * self.step
    }

    /// The numbers of the start vectors the `shard` takes among the
    /// `count` of the block at the position `b` of the complete list:
    /// those with `(b + i) % shard.count == shard.index`, judged by a
    /// modular addition that cannot overflow.
    pub(super) fn of(b: usize, count: usize, shard: Shard) -> Progression {
        let step = shard.count();
        let first = (shard.index() + step - b % step) % step;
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
pub(super) struct Whole {
    /// Bytes held by the operators.
    pub(super) resident: usize,

    /// Bytes held by the kept contributions and the records of the
    /// blocks.
    pub(super) kept: usize,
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
    let partition = SampleEstimate {
        mean: z,
        error: sums.spread(&gradient),
    };
    // `E = A / Z`
    gradient[0] = -a / (z * z);
    gradient[1] = 1.0 / z;
    let energy = SampleEstimate {
        mean: u,
        error: sums.spread(&gradient),
    };
    // `C = beta^2 (B / Z - (A / Z)^2)`
    gradient[0] = (2.0 * u * a - b) / (z * z);
    gradient[1] = -2.0 * u / z;
    gradient[2] = 1.0 / z;
    let heat = SampleEstimate {
        mean: beta * beta * (b / z - u * u),
        error: beta * beta * sums.spread(&gradient),
    };
    // `F = e_ref - ln Z / beta`
    let free = if beta == 0.0 {
        None
    } else {
        gradient.fill(0.0);
        gradient[0] = -1.0 / (beta * z);
        Some(SampleEstimate {
            mean: e_ref - z.ln() / beta,
            error: sums.spread(&gradient),
        })
    };
    // `S = ln Z + beta (U - E_min)`, `Z` on the scale of `E_min`: `Z`
    // enters through `U = A / Z` as well
    gradient.fill(0.0);
    gradient[0] = (1.0 - beta * u) / z;
    gradient[1] = beta / z;
    let entropy = SampleEstimate {
        mean: z.ln() + beta * (u - e_ref),
        error: sums.spread(&gradient),
    };
    // `<O> = O_trace / Z`
    let observables = (0..width - 3)
        .map(|j| {
            gradient.fill(0.0);
            gradient[0] = -total[3 + j] / (z * z);
            gradient[3 + j] = 1.0 / z;
            SampleEstimate {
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

/// The bytes one start vector adds to the contributions kept for the
/// reduction: its record and, per inverse temperature, the slot of a row
/// and the row of `3 + observables` numbers.
///
/// Returns `None` when it does not fit a `usize`.
pub(super) fn per_sample(betas: usize, observables: usize) -> Option<usize> {
    observables
        .checked_add(3)?
        .checked_mul(8)?
        .checked_add(size_of::<Vec<f64>>())?
        .checked_mul(betas)?
        .checked_add(size_of::<Contribution>())
}

/// Note the path and the number of samples at a time of a block whose
/// samples start; nothing outside the tests.
#[cfg(test)]
pub(super) fn note(path: Path, at_once: usize) {
    DISPATCHED.with(|dispatched| dispatched.borrow_mut().push((path, at_once)));
}

/// Note the path and the number of samples at a time of a block whose
/// samples start; nothing outside the tests.
#[cfg(not(test))]
pub(super) fn note(_: Path, _: usize) {}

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

/// A vector of the unit norm, uniform in the cube and normalized: the
/// pseudo-random vector of the `seed` for the sample `i` of the block
/// `b`. Of the mean zero and the covariance `1 / dim` of a vector
/// uniform on the sphere, so that the estimates stay unbiased, though
/// not isotropic.
fn random_unit(dim: usize, seed: u64, b: usize, i: usize) -> Vec<Complex> {
    let mut noise = Noise(mixed(seed, b, i));
    let mut v: Vec<Complex> = (0..dim).map(|_| noise.next()).collect();
    let norm = v.iter().map(|z| z.abs_sqr()).sum::<f64>().sqrt();
    v.iter_mut().for_each(|z| *z = z.scale(norm.recip()));
    v
}

/// The start vector `i` of the block `b` of `dim` states.
pub(super) fn start_of(
    start: StartKind,
    dim: usize,
    seed: u64,
    b: usize,
    i: usize,
) -> Vec<Complex> {
    match start {
        StartKind::Random => random_unit(dim, seed, b, i),
        StartKind::Basis => {
            let mut v = vec![Complex::ZERO; dim];
            v[i] = Complex::ONE;
            v
        }
    }
}

/// Reject unusable options and inverse temperatures.
pub(super) fn check(opts: &FtlmOpts, betas: &[f64]) -> Result<(), Error> {
    if opts.krylov == 0 {
        return Err(Error::InvalidInput(
            "ftlm: at least one Krylov vector is needed".to_owned(),
        ));
    }
    if opts.start == StartKind::Random && opts.samples < 2 {
        return Err(Error::InvalidInput(format!(
            "ftlm: at least two samples for the standard errors of StartKind::Random, got {}",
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
/// samples for `StartKind::Random`, an inverse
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
pub(super) fn ftlm_as(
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

/// The number of the start vectors of a block of `dim` states under the
/// `opts`: the samples of a random start, the states of the block for a
/// basis start, none for a block without a state.
pub(super) fn samples_of(dim: usize, opts: &FtlmOpts) -> usize {
    if dim == 0 {
        return 0;
    }
    match opts.start {
        StartKind::Random => opts.samples,
        StartKind::Basis => dim,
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
pub(super) fn ftlm_within(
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
        data.push((dim, opts.start == StartKind::Random, contributions));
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
pub(super) fn take_block(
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
pub(super) fn assemble(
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

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::Instant;

    use crate::basis::{Charge, Factor, FactorId, Sector, Spin};
    use crate::blocks::{BlockBasis, Kind, Projection};
    use crate::diagonalization::{DiagOpts, ThermalState};
    use crate::models::{Heisenberg, Model};
    use crate::ops::{Action, Allocations, Elem, Term};
    use crate::symmetry::SymmetryMethod;
    use crate::symmetry::Translation;

    use crate::budget::EIGH_COPIES;
    use crate::ops::PARALLEL_ROWS;

    use crate::budget::dense;
    use crate::dense::{Matrix, eigh};
    use crate::diagonalization::diagonalize;
    use crate::models::{heisenberg_model, hubbard_chain};
    use crate::ops::{allocations, forget_allocations};
    use crate::symmetry::build_blocks;

    use crate::testing::hubbard;
    use crate::testing::hubbard_ring;
    use crate::testing::{fock_blocks, ring_symmetries, ring_translation, structured};

    use super::super::ftlm_tail::Tail;

    use super::super::ftlm_tail::{ftlm_tail, tail_within};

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
            start: StartKind::Basis,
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
            for (k, block) in dense.blocks().iter().enumerate() {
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
            Sector::new(space, &[Charge::Sz2((sites % 2) as isize)]).expect("sector"),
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
            Sector::new(space, &[Charge::Sz2(1)]).expect("sector"),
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

    /// `ftlm` with `StartKind::Basis` and a Krylov space of the dimension of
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
        let evals = &dense.blocks()[0].evals;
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
                start: StartKind::Basis,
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
    /// the small parity blocks of the 5-site ring, with `StartKind::Basis`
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
                &[SymmetryMethod::Numbers, SymmetryMethod::Involution],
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

    /// `ftlm` with `StartKind::Basis` and a Krylov space of the dimension of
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
            &[SymmetryMethod::Numbers, SymmetryMethod::Su2],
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
            .zip(&state.diagonalized().blocks()[0].evals)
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
                start: StartKind::Basis,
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
        let dense_of = |methods: &[SymmetryMethod]| -> Vec<BlockBasis> {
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
        let spin = dense_of(&[SymmetryMethod::Numbers, SymmetryMethod::Su2]);
        let of = |dimension: usize| -> BlockBasis {
            spin.iter()
                .find(|block| block.len() == dimension)
                .cloned()
                .unwrap_or_else(|| panic!("the block of {dimension} states"))
        };
        let largest = |methods: &[SymmetryMethod]| -> BlockBasis {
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
                largest(&[
                    SymmetryMethod::Numbers,
                    SymmetryMethod::Su2,
                    SymmetryMethod::Translation,
                ]),
            ),
            (
                "the inversion with the translation",
                largest(&[
                    SymmetryMethod::Numbers,
                    SymmetryMethod::Involution,
                    SymmetryMethod::Translation,
                ]),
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
                .map(|i| start_of(StartKind::Random, dim, 0x1234_5678, 0, i))
                .collect();
            starts.extend((0..3).map(|i| start_of(StartKind::Basis, dim, 0, 0, i)));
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
}
