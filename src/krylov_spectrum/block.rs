//
// Project : RustED (风荷)
// File    : src/krylov_spectrum/block.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : how a call of the stochastic methods takes its blocks: the
//           path of a block, the limits of a call and what it holds, the
//           start vectors handled at once and the tasks run over them
//

use std::f64::consts::TAU;
use std::mem::size_of;

use fir::complex::Complex;

#[cfg(feature = "parallel")]
use rayon::iter::{IntoParallelIterator, ParallelIterator};

use crate::basis::Space;
use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::ops::{Action, Expr};
use crate::rng::Rng;

use crate::budget::{DENSE_BUDGET, EIGH_COPIES};

use crate::budget::dense;
use crate::rng::mixed;
use crate::vector::{normalize, project};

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
    pub(crate) fn bytes(
        self,
        dim: usize,
        krylov: usize,
        betas: usize,
        observables: usize,
    ) -> usize {
        self.admitted(krylov, betas, observables)
            .saturating_mul(dim)
            .saturating_mul(size_of::<Complex>())
    }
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
    pub(crate) resident: usize,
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

/// The operators of a block of a call, the Hamiltonian and the
/// observables, built one at a time within what the call holds and
/// charged to it while the block lasts.
pub(crate) struct Operators<'a> {
    /// The Hamiltonian of the block.
    pub(crate) action: Action<'a>,

    /// The observables of the block, in the order of the call.
    pub(crate) ops: Vec<Action<'a>>,

    /// Bytes of the Hamiltonian charged to what the call holds.
    action_bytes: usize,

    /// Bytes of the list of the observables charged to what it keeps.
    ops_bytes: usize,

    /// Bytes of the observables charged to what the call holds.
    ops_resident: usize,
}

impl Operators<'_> {
    /// The Hamiltonian `h`, then the `observables`, each built within
    /// what the call `held` holds already against the `limits`; the
    /// operator of an observable that is refused is reported by `refuse`.
    ///
    /// # Errors
    /// Returns the errors of `Action::on_block_within`, those of an
    /// observable through `refuse`.
    pub(crate) fn build<'a>(
        space: &Space,
        h: &Expr,
        observables: &[Expr],
        basis: &'a BlockBasis,
        held: &mut Held,
        limits: Limits,
        refuse: impl Fn(usize, Error) -> Error,
    ) -> Result<Operators<'a>, Error> {
        let (peak, resident) = held.allowances(limits)?;
        let action = Action::on_block_within(space, h, basis, true, peak, resident, true)?;
        let action_bytes = action.bytes();
        held.resident += action_bytes;
        let mut ops: Vec<Action> = Vec::with_capacity(observables.len());
        let ops_bytes = ops.capacity() * size_of::<Action>();
        held.kept += ops_bytes;
        // what the observables hold, released with the block
        let mut ops_resident = 0usize;
        for (o, expr) in observables.iter().enumerate() {
            let (peak, resident) = held.allowances(limits)?;
            let built = Action::on_block_within(space, expr, basis, true, peak, resident, true)
                .map_err(|error| refuse(o, error))?;
            let bytes = built.bytes();
            held.resident += bytes;
            ops_resident += bytes;
            ops.push(built);
        }
        Ok(Operators {
            action,
            ops,
            action_bytes,
            ops_bytes,
            ops_resident,
        })
    }

    /// The operators go with the block: their bytes are refunded.
    pub(crate) fn release(self, held: &mut Held) {
        let Self {
            action,
            ops,
            action_bytes,
            ops_bytes,
            ops_resident,
        } = self;
        drop(ops);
        drop(action);
        held.resident -= action_bytes + ops_resident;
        held.kept -= ops_bytes;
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

/// `Error::CapacityExceeded` for a count that does not fit a `usize`:
/// the largest number of bytes against the `limit`.
pub(crate) fn uncountable(limit: usize) -> Error {
    Error::CapacityExceeded {
        requested: usize::MAX,
        limit,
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

/// The Gaussian start vector `r` of the block `b`: the vector of the
/// generator of the `seed` for it, projected onto the complement of the
/// `low` states and normalized, isotropic in that complement. Without
/// `low` states it is the Gaussian vector itself, the start of
/// `canonical_tpq`.
pub(crate) fn gaussian_start(
    seed: u64,
    b: usize,
    r: usize,
    dim: usize,
    low: &[Vec<Complex>],
) -> Vec<Complex> {
    // mixed as `ftlm` mixes the seeds of its start vectors, and never
    // zero: a state of zero is one the generator would keep
    let mut rng = Rng(mixed(seed, b, r) | 1);
    let mut v = gaussian_unit(dim, &mut rng);
    project(&mut v, low);
    normalize(&mut v);
    v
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
            .map_err(|error| {
                Error::InvalidInput(format!(
                    "a pool of {at_once} threads could not be built: {error}"
                ))
            })?;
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
pub(crate) fn at_once(basis_bytes: usize, budget: usize) -> usize {
    #[cfg(feature = "parallel")]
    let threads = rayon::current_num_threads();
    #[cfg(not(feature = "parallel"))]
    let threads = 1;
    (budget / basis_bytes.max(1)).clamp(1, threads.max(1))
}
